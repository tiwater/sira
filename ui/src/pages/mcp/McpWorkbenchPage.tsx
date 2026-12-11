import { useEffect, useId, useRef, useState } from "react"
import { IconAlertTriangle, IconCheck, IconLock } from "@tabler/icons-react"
import { EmptyState } from "../../components/empty-state"
import { EvidenceBadge } from "../../components/evidence-badge"
import { ItemSwitcher } from "../../components/item-switcher"
import { LoadingState } from "../../components/loading-state"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "../../components/ui/alert-dialog"
import { Button } from "../../components/ui/button"
import { Checkbox } from "../../components/ui/checkbox"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "../../components/ui/hover-card"
import { Input } from "../../components/ui/input"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../../components/ui/tabs"
import { Textarea } from "../../components/ui/textarea"
import { SimpleTooltip } from "../../components/ui/tooltip"
import { request, seedReadCache, useRead } from "../../lib/api"
import { useStoredState } from "../../lib/storage"
import { CopyRecord, RecordView } from "../audit/RecordHelpers"

interface ToolSchema {
  properties?: Record<string, { default?: unknown }>
  required?: string[]
}

function schemaDefaults(schema?: ToolSchema) {
  return Object.fromEntries(
    Object.entries(schema?.properties ?? {})
      .filter(([, property]) => property && Object.hasOwn(property, "default"))
      .map(([name, property]) => [name, property.default])
  )
}

interface ToolAnnotations {
  readOnlyHint?: boolean
  idempotentHint?: boolean
  destructiveHint?: boolean
  siraReconciliationRequired?: boolean
}

function classifyTool(annotations?: unknown) {
  const ann = (annotations && typeof annotations === "object" ? annotations : {}) as ToolAnnotations
  const readOnly = Boolean(ann.readOnlyHint)
  const idempotent = ann.idempotentHint !== false
  const destructive = Boolean(ann.destructiveHint)
  const journaled = Boolean(ann.siraReconciliationRequired || !idempotent || destructive)
  return { readOnly, idempotent, destructive, journaled }
}

interface Catalog {
  catalog_id?: string | null
  endpoint_label?: string
  server_info?: {
    name?: string
    evidence_source?: string
    execution_authority?: string
    perception_owner?: string
  } | null
  tools?: { name: string; description?: string; inputSchema?: ToolSchema; annotations?: ToolAnnotations }[]
  resources?: { uri: string; name?: string }[]
  wire_log?: {
    method: string
    t: string
    ok?: boolean
    latency_ms?: number
    request: unknown
    response: unknown
    journal_id?: string
  }[]
  prompt_contract_preview?: string
}

interface ResourceContent {
  uri?: string
  mimeType?: string
  text?: string
  blob?: string
}

interface InspectorReply {
  state: Catalog
  journal_id?: string
  latency_ms?: number
  outcome_unconfirmed?: boolean
  response: { result?: { contents?: ResourceContent[] }; error?: unknown }
}

const imageResourceTypes = new Set(["image/jpeg", "image/png", "image/webp", "image/gif", "image/svg+xml"])

function ResourceResponse({ reply }: { reply: InspectorReply }) {
  const contents = reply.response?.result?.contents ?? []
  if (!contents.length) return <RecordView value={reply.response} className="max-h-72" />
  return (
    <div className="space-y-2">
      {contents.map((item, index) => (
        <section key={index} className="space-y-1.5 border-b py-2">
          <p className="muted break-all font-mono">{[item.uri, item.mimeType].filter(Boolean).join(" · ")}</p>
          {typeof item.text === "string" && <RecordView value={item.text} className="max-h-72" />}
          {typeof item.blob === "string" && item.mimeType && imageResourceTypes.has(item.mimeType) && (
            <img
              className="max-h-72 max-w-full rounded-md"
              src={`data:${item.mimeType};base64,${item.blob}`}
              alt="MCP resource preview"
            />
          )}
          {typeof item.blob === "string" && (!item.mimeType || !imageResourceTypes.has(item.mimeType)) && (
            <p className="muted">Binary · {item.blob.length} base64 chars</p>
          )}
        </section>
      ))}
    </div>
  )
}

export function McpWorkbenchPage() {
  const argsId = useId()
  const journalId = useId()
  const locked = useRef(false)
  const [tab, setTab] = useState("tools")
  const [reviewedWire, setReviewedWire] = useState(false)
  const [unconfirmed, setUnconfirmed] = useState(() => {
    try {
      return sessionStorage.getItem("sira.unconfirmed-mcp-call") === "true"
    } catch {
      return false
    }
  })
  function recordUnconfirmed(value: boolean) {
    setUnconfirmed(value)
    setReviewedWire(false)
    try {
      if (value) sessionStorage.setItem("sira.unconfirmed-mcp-call", "true")
      else sessionStorage.removeItem("sira.unconfirmed-mcp-call")
    } catch {}
  }

  const [filter, setFilter] = useState("")
  const [transport, setTransport] = useStoredState("sira.mcp.transport", "auto", (v) =>
    typeof v === "string" && ["auto", "active"].includes(v) ? v : undefined
  )
  const [confirmation, setConfirmation] = useState<{ tool_name: string; arguments: object; use_journal: boolean }>()
  const [journal, setJournal] = useStoredState("sira.mcp.journal", true, (v) => (typeof v === "boolean" ? v : undefined))
  const [result, setResult] = useState<{ kind: string; reply: InspectorReply }>()
  const [catalog, setCatalog] = useState<Catalog>()
  const saved = useRead<Catalog>("mcp/state", 0, 0, undefined, { staleTime: 30_000 })
  const data = catalog ?? saved?.data
  const initialTool = (() => {
    const list = saved?.data?.tools
    if (!list?.length) return undefined
    return list.find((t) => classifyTool(t.annotations).journaled) ?? list[0]
  })()
  const [selection, select] = useState(() => initialTool?.name ?? "")
  const [args, setArgs] = useState(() => JSON.stringify(schemaDefaults(initialTool?.inputSchema), null, 2))
  const [status, setStatus] = useState("")
  const [pending, setPending] = useState(false)
  const autoDiscovered = useRef(Boolean(saved?.data?.tools?.length))

  function pickTool(toolName: string, toolsList?: Catalog["tools"]) {
    select(toolName)
    const selectedTool = (toolsList ?? data?.tools)?.find((item) => item.name === toolName)
    setArgs(JSON.stringify(schemaDefaults(selectedTool?.inputSchema), null, 2))
    setStatus("")
  }

  async function discover() {
    if (locked.current || unconfirmed) return
    locked.current = true
    setPending(true)
    setStatus("")
    try {
      const next = await request<Catalog>("mcp/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transport }),
      })
      seedReadCache("mcp/state", next)
      setCatalog(next)
      setFilter("")
      setResult(undefined)
      const list = next.tools ?? []
      const preferred = list.find((t) => classifyTool(t.annotations).journaled) ?? list[0]
      if (preferred) pickTool(preferred.name, list)
      else select("")
    } catch (err) {
      setStatus(String(err))
    } finally {
      locked.current = false
      setPending(false)
    }
  }

  useEffect(() => {
    if (autoDiscovered.current || !saved?.data || unconfirmed) return
    if (saved.data.tools?.length) {
      autoDiscovered.current = true
      if (!selection) {
        const preferred = saved.data.tools.find((t) => classifyTool(t.annotations).journaled) ?? saved.data.tools[0]
        if (preferred) pickTool(preferred.name, saved.data.tools)
      }
      return
    }
    autoDiscovered.current = true
    void discover()
  }, [saved?.data, unconfirmed])

  async function refreshWire() {
    if (locked.current) return
    locked.current = true
    setPending(true)
    setStatus("")
    try {
      const next = await request<Catalog>("mcp/state")
      seedReadCache("mcp/state", next)
      setCatalog(next)
      setTab("wire")
      setReviewedWire(true)
    } catch (err) {
      setStatus(String(err))
    } finally {
      locked.current = false
      setPending(false)
    }
  }

  async function invoke(path: string, body: object) {
    if (locked.current || (path === "call" && unconfirmed)) return
    locked.current = true
    setPending(true)
    setStatus("")
    setResult(undefined)
    try {
      const reply = await request<InspectorReply | { status: "catalog_changed" }>("mcp/" + path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...body, catalog_id: data?.catalog_id }),
      })
      if ("status" in reply) {
        seedReadCache("mcp/state", {})
        setCatalog({})
        select("")
        setStatus("MCP connection changed. Run Discover again.")
        return
      }
      seedReadCache("mcp/state", reply.state)
      setCatalog(reply.state)
      setResult({ kind: path, reply })
      if (reply.outcome_unconfirmed) {
        recordUnconfirmed(true)
        setStatus("Unconfirmed tool outcome. Refresh and review the wire log first.")
      }
    } catch (err) {
      if (path === "call") {
        recordUnconfirmed(true)
        setStatus("Tool outcome unconfirmed. Review wire log before retrying. " + String(err))
      } else {
        setStatus("Resource read failed. " + String(err))
      }
    } finally {
      locked.current = false
      setPending(false)
    }
  }

  function callTool() {
    if (locked.current || unconfirmed) return
    let parsed: unknown
    try {
      parsed = JSON.parse(args)
    } catch {
      setStatus("Invalid JSON arguments.")
      return
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      setStatus("Arguments must be a JSON object.")
      return
    }
    const missing = (tool?.inputSchema?.required ?? []).filter((name) => !Object.hasOwn(parsed, name))
    if (missing.length) {
      setStatus("Missing required arguments: " + missing.join(", "))
      return
    }
    setStatus("")
    setConfirmation({ tool_name: selection, arguments: parsed, use_journal: journal })
  }

  const tool = data?.tools?.find((item) => item.name === selection)
  const visibleTools = (data?.tools ?? []).filter(
    (item) =>
      item.name === selection ||
      (item.name + " " + (item.description || "")).toLowerCase().includes(filter.toLowerCase())
  )

  if (!data && !saved) return <LoadingState label="Loading MCP inspector" />
  return (
    <>
      <h1 className="sr-only">MCP contract inspector</h1>
      <p className="text-xs leading-relaxed text-muted-foreground">
        Read tools inspect the contract. Actuation calls dispatch on the host outside a frozen run, so use them only to diagnose a receipt.
      </p>
      <section className="min-w-0 space-y-2">
        <Tabs value={tab} onValueChange={setTab}>
          <div className="flex flex-wrap items-center gap-1.5">
            <TabsList className="h-7">
              <TabsTrigger value="tools" className="text-xs">
                Tools{data?.tools?.length ? ` (${data.tools.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="resources" className="text-xs">
                Resources{data?.resources?.length ? ` (${data.resources.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="contract" className="text-xs">
                Contract
              </TabsTrigger>
              <TabsTrigger value="wire" className="text-xs">
                Wire{data?.wire_log?.length ? ` (${data.wire_log.length})` : ""}
              </TabsTrigger>
            </TabsList>
            <div className="ml-auto flex flex-wrap items-center gap-1.5">
              {data?.endpoint_label && <span className="muted max-w-60 truncate font-mono">{data.endpoint_label}</span>}
              <ItemSwitcher
                value={transport}
                onValueChange={setTransport}
                disabled={pending || unconfirmed}
                label="MCP connection"
                className="h-7 w-40 text-xs"
                options={[
                  { value: "auto", label: "Configured" },
                  { value: "active", label: "Active host" },
                ]}
              />
              <Button size="xs" disabled={pending || unconfirmed} onClick={discover}>
                {pending ? "Discovering…" : "Discover"}
              </Button>
            </div>
          </div>

          {(status || saved?.error) && <p role="alert" className="notice notice-error mt-2">{status || saved?.error}</p>}
          {unconfirmed && (
            <section className="notice notice-warning mt-2 space-y-1.5" aria-label="MCP outcome reconciliation">
              <p className="text-xs font-medium">Tool call outcome unconfirmed.</p>
              <div className="flex flex-wrap gap-1.5">
                <Button size="xs" variant="outline" disabled={pending} onClick={refreshWire}>
                  Refresh wire log
                </Button>
                <Button
                  size="xs"
                  variant="outline"
                  disabled={pending || !reviewedWire}
                  onClick={() => {
                    recordUnconfirmed(false)
                    setStatus("")
                  }}
                >
                  Mark reviewed
                </Button>
              </div>
            </section>
          )}

          <TabsContent value="tools" className="mt-2 space-y-2">
            {data && !data.tools?.length && !pending ? (
              <EmptyState message="No tools loaded." hint="Use Discover to fetch the active host's MCP tools and safety annotations." />
            ) : !data?.tools?.length && pending ? (
              <LoadingState label="Discovering MCP tools" />
            ) : (
              <div className="grid gap-3 lg:grid-cols-[minmax(16rem,21rem)_minmax(0,1fr)]">
                <div className="flex min-w-0 flex-col gap-1.5">
                  <Input
                    value={filter}
                    onChange={(event) => setFilter(event.target.value)}
                    aria-label="Filter tools"
                    placeholder="Filter tools…"
                    className="h-7 text-xs"
                  />
                  {visibleTools.length ? (
                    <div className="max-h-[calc(100dvh-10.5rem)] space-y-2 overflow-y-auto">
                      {(
                        [
                          ["Read", visibleTools.filter((item) => classifyTool(item.annotations).readOnly)],
                          ["Actuation", visibleTools.filter((item) => !classifyTool(item.annotations).readOnly)],
                        ] as const
                      ).map(([group, items]) =>
                        items.length ? (
                          <section key={group} aria-label={`${group} MCP tools`}>
                            <h2 className="mb-1 px-0.5 text-2xs font-medium text-muted-foreground">{group}</h2>
                            <ul className="divide-y overflow-hidden rounded-lg border bg-card">
                              {items.map((item) => {
                                const cls = classifyTool(item.annotations)
                                const isSelected = item.name === selection
                                return (
                                  <li key={item.name}>
                                    <button
                                      type="button"
                                      onClick={() => pickTool(item.name)}
                                      className={`w-full px-2.5 py-2 text-left transition-colors ${
                                        isSelected ? "bg-accent text-accent-foreground" : "hover:bg-muted/60"
                                      }`}
                                    >
                                      <div className="flex items-center justify-between gap-1.5">
                                        <span className="truncate font-mono text-xs font-medium">{item.name}</span>
                                        <span
                                          className={`shrink-0 rounded px-1.5 py-0.5 text-2xs font-medium ${
                                            cls.journaled
                                              ? "bg-warning/20 text-foreground ring-1 ring-warning/40"
                                              : cls.readOnly
                                                ? "bg-muted text-muted-foreground"
                                                : "bg-secondary text-secondary-foreground"
                                          }`}
                                        >
                                          {cls.journaled ? "Journaled" : cls.readOnly ? "Read-only" : "Actuation"}
                                        </span>
                                      </div>
                                      {item.description && (
                                        <p className="mt-0.5 line-clamp-1 text-2xs text-muted-foreground">{item.description}</p>
                                      )}
                                    </button>
                                  </li>
                                )
                              })}
                            </ul>
                          </section>
                        ) : null
                      )}
                    </div>
                  ) : (
                    <EmptyState compact message="No matching tools.">
                      <Button size="xs" variant="outline" onClick={() => setFilter("")}>
                        Clear filter
                      </Button>
                    </EmptyState>
                  )}
                </div>

                <div className="min-w-0 space-y-2">
                  {tool ? (
                    (() => {
                      const cls = classifyTool(tool.annotations)
                      return (
                        <>
                          <div className="space-y-2 rounded-lg border bg-card p-3">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <h2 className="font-mono text-sm font-semibold text-foreground">{tool.name}</h2>
                              <div className="flex flex-wrap items-center gap-1 text-2xs">
                                {cls.journaled && (
                                  <SimpleTooltip content="SQLite WAL intent journal · query-first reconciliation required">
                                    <span className="inline-flex cursor-default items-center gap-1 rounded bg-warning/20 px-1.5 py-0.5 font-medium text-foreground ring-1 ring-warning/40">
                                      <IconLock size={11} aria-hidden />
                                      Journaled
                                    </span>
                                  </SimpleTooltip>
                                )}
                                {cls.destructive && <span className="tag">destructive</span>}
                                <span className="tag">{cls.readOnly ? "read-only" : "actuation"}</span>
                                {!cls.idempotent && <span className="tag">non-idempotent</span>}
                                <HoverCard>
                                  <HoverCardTrigger asChild>
                                    <button
                                      type="button"
                                      className="rounded border bg-muted/55 px-1.5 py-0.5 font-mono text-2xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                                    >
                                      Schema
                                    </button>
                                  </HoverCardTrigger>
                                  <HoverCardContent align="end" className="w-96 p-2">
                                    <RecordView value={{ inputSchema: tool.inputSchema, annotations: tool.annotations }} className="max-h-64" />
                                  </HoverCardContent>
                                </HoverCard>
                              </div>
                            </div>
                            {tool.description && <p className="text-xs text-muted-foreground">{tool.description}</p>}
                            <div className="space-y-1.5 pt-1">
                              <Textarea
                                id={argsId}
                                aria-label="JSON arguments"
                                value={args}
                                onChange={(e) => setArgs(e.target.value)}
                                rows={5}
                                className="border-0 bg-muted font-mono text-xs"
                              />
                              <div className="flex flex-wrap items-center gap-2 pt-0.5">
                                <SimpleTooltip
                                  content={
                                    cls.journaled
                                      ? "Required for non-idempotent tools before dispatch"
                                      : "Record call in local SQLite WAL intent journal"
                                  }
                                >
                                  <div className="flex items-center gap-1.5">
                                    <Checkbox id={journalId} checked={journal} onCheckedChange={(value) => setJournal(value === true)} />
                                    <label htmlFor={journalId} className="cursor-pointer text-xs">
                                      WAL journal
                                    </label>
                                  </div>
                                </SimpleTooltip>
                                <Button size="xs" className="ml-auto" disabled={pending || unconfirmed} onClick={callTool}>
                                  Call tool
                                </Button>
                              </div>
                            </div>
                          </div>
                          <details className="rounded-lg border bg-card px-3 py-2 text-xs">
                            <summary className="cursor-pointer font-medium text-muted-foreground hover:text-foreground">
                              Input schema &amp; annotations
                            </summary>
                            <RecordView value={{ inputSchema: tool.inputSchema, annotations: tool.annotations }} className="mt-2 max-h-64" />
                          </details>
                        </>
                      )
                    })()
                  ) : (
                    <EmptyState compact message="Select a tool on the left to inspect its schema and invoke it." />
                  )}
                </div>
              </div>
            )}
          </TabsContent>

          <TabsContent value="resources" className="mt-2">
            {data?.resources?.length ? (
              <ul className="flex flex-wrap gap-1.5">
                {data.resources.map((resource) => (
                  <li key={resource.uri}>
                    <Button size="xs" variant="outline" className="font-mono" disabled={pending} onClick={() => invoke("read_resource", { uri: resource.uri })}>
                      {resource.name || resource.uri}
                    </Button>
                  </li>
                ))}
              </ul>
            ) : (
              <EmptyState message="No resources loaded." />
            )}
          </TabsContent>

          <TabsContent value="contract" className="mt-2">
            <CopyRecord label="MCP contract" text={data?.prompt_contract_preview} className="max-h-[calc(100dvh-9rem)]" />
          </TabsContent>

          <TabsContent value="wire" className="mt-2 space-y-1.5">
            {data?.wire_log?.length ? (
              <div className="divide-y rounded-lg border bg-card px-3">
                {[...data.wire_log].reverse().map((entry, index) => {
                  const failed = entry.ok === false
                  return (
                    <details className="py-1.5 text-xs" key={index}>
                      <summary className="flex flex-wrap items-center gap-2 font-mono tabular-nums">
                        <span
                          className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-2xs font-medium ${
                            failed
                              ? "bg-destructive/15 text-destructive ring-1 ring-destructive/30"
                              : "bg-secondary text-secondary-foreground"
                          }`}
                        >
                          {failed ? <IconAlertTriangle size={11} aria-hidden /> : <IconCheck size={11} aria-hidden />}
                          {entry.method}
                        </span>
                        <span className="text-2xs text-muted-foreground">{entry.t}</span>
                        {typeof entry.latency_ms === "number" && (
                          <span className="text-2xs text-muted-foreground">{entry.latency_ms.toFixed(1)} ms</span>
                        )}
                        {entry.journal_id && (
                          <span className="inline-flex items-center gap-1 rounded bg-warning/15 px-1.5 py-0.5 text-2xs text-foreground ring-1 ring-warning/35">
                            <IconLock size={10} aria-hidden />
                            journaled
                          </span>
                        )}
                      </summary>
                      <RecordView value={entry} className="mt-1.5 max-h-72" />
                    </details>
                  )
                })}
              </div>
            ) : (
              <EmptyState message="No wire exchanges recorded." />
            )}
          </TabsContent>
        </Tabs>

        <AlertDialog open={Boolean(confirmation)} onOpenChange={(open) => { if (!open) setConfirmation(undefined) }}>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle className="flex flex-wrap items-center gap-2">
                <span>Call {confirmation?.tool_name}?</span>
                <EvidenceBadge source={data?.server_info?.evidence_source} />
              </AlertDialogTitle>
              <AlertDialogDescription>Submit arguments to {data?.endpoint_label || "active host"}.</AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Cancel</AlertDialogCancel>
              <AlertDialogAction
                disabled={pending || unconfirmed || !confirmation}
                onClick={() => {
                  if (confirmation) void invoke("call", confirmation)
                }}
              >
                Call tool
              </AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>

        {result && (
          <section className="space-y-1.5 border-t pt-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium">Response</span>
              {result.reply.latency_ms != null && <span className="muted font-mono tabular-nums">{result.reply.latency_ms} ms</span>}
            </div>
            {result.kind === "read_resource" ? (
              <ResourceResponse reply={result.reply} />
            ) : (
              <RecordView value={{ response: result.reply.response, journal_id: result.reply.journal_id }} className="max-h-72" />
            )}
          </section>
        )}
      </section>
    </>
  )
}
