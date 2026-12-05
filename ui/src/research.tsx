import { EmptyState } from "./components/empty-state"
import { LoadingState } from "./components/loading-state"
import { IntentJournal, type JournalEntry } from "./components/intent-journal"
import { CodeView, type CodeLanguage } from "./components/code-view"
import { EventLogView } from "./components/event-log-view"
import { EvidenceBadge } from "./components/evidence-badge"
import { useNavigate, useSearchParams } from "react-router"
import { IconAlertTriangle, IconCheck, IconCopy, IconLock, IconPlayerPlay, IconRefresh, IconShieldCheck } from "@tabler/icons-react"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "./components/ui/alert-dialog"
import { Checkbox } from "./components/ui/checkbox"
import { Input } from "./components/ui/input"
import { Textarea } from "./components/ui/textarea"
import { lazy, Suspense, useEffect, useId, useRef, useState } from "react"
import { ItemSwitcher } from "./components/item-switcher"
import { HostControls } from "./components/host-controls"
import { Button } from "./components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs"
import { agentLabel, base, prefetchRead, request, seedReadCache, useRead } from "./lib/api"
import { useStoredState } from "./lib/storage"
import { useWorkspace } from "./workspace"

const ReviewRounds = lazy(() => import("./components/review-rounds"))

function RecordView({
  value,
  lang,
  className = "max-h-[calc(100dvh-11rem)]",
}: {
  value: unknown
  lang?: CodeLanguage
  className?: string
}) {
  const isString = typeof value === "string"
  const text = isString ? value : JSON.stringify(value, null, 2)
  const resolvedLang: CodeLanguage = lang ?? (isString ? "plain" : "json")
  return <CodeView code={text} lang={resolvedLang} className={className} />
}

function CopyRecord({
  label,
  text,
  lang = "plain",
  className,
}: {
  label: string
  text?: string
  lang?: CodeLanguage
  className?: string
}) {
  const [status, setStatus] = useState("")
  return (
    <section className="space-y-1">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-muted-foreground">{label}</span>
        <div className="flex items-center gap-2">
          {status && <span className="muted" role="status">{status}</span>}
          <Button
            size="xs"
            variant="ghost"
            aria-label={`Copy ${label.toLowerCase()}`}
            disabled={!text}
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(text ?? "")
                setStatus("Copied")
              } catch {
                setStatus("Copy unavailable")
              }
            }}
          >
            Copy
          </Button>
        </div>
      </div>
      {text ? (
        <RecordView value={text} lang={lang} className={className} />
      ) : (
        <EmptyState compact message={`No ${label.toLowerCase()} recorded.`} />
      )}
    </section>
  )
}

interface ModelCall {
  call_id: number
  origin?: string
  status?: string
  model?: string
  provider?: string
  reasoning_effort?: string
  recorded_utc?: string
  wall_s?: number
  prompt_chars?: number
  response_chars?: number
  prompt?: string
  raw_response?: string
  persisted?: boolean
}
interface PersistedJournalRow {
  source_db: string
  id: string
  tool: string
  command_id?: string | null
  status: string
  latency_ms?: number | null
  spatial_cursor?: { epoch?: number; revision?: number; scene_id?: string } | null
  request?: unknown
  receipt?: unknown
}
interface McpSafetyTool {
  name: string
  description?: string
  read_only: boolean
  idempotent: boolean
  destructive: boolean
  journaled: boolean
}
interface McpSafetySummary {
  endpoint_label?: string
  tools_sha256: string
  total_tools: number
  journaled_tools: string[]
  destructive_tools: string[]
  read_only_tools: string[]
  actuation_tools: string[]
  tools: McpSafetyTool[]
}
interface DiagnosticRun {
  run_index: number
  label?: string
  stage?: string
  source?: string
  source_sha256?: string
  status?: string
  methods?: string[]
  journal_entries?: JournalEntry[]
}

function PersistedJournalTable({ rows }: { rows: PersistedJournalRow[] }) {
  if (!rows.length) {
    return (
      <EmptyState
        compact
        message="No SQLite intent-journal records yet."
        hint="Non-idempotent MCP calls (such as activate_workstation) are committed to SQLite WAL before dispatch."
      />
    )
  }
  return (
    <div className="overflow-x-auto rounded-lg border bg-card">
      <table className="w-full text-left text-xs tabular-nums">
        <thead className="bg-muted/70 text-muted-foreground">
          <tr>
            {["Tool", "Command / Intent ID", "Receipt status", "Spatial cursor", "Latency", "Payload"].map((label) => (
              <th key={label} scope="col" className="px-2.5 py-1.5 font-medium">
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const unknown = /unknown|pending|timeout|unreconciled/i.test(row.status)
            return (
              <tr key={`${row.source_db}:${row.id}`} className="border-t align-top">
                <td className="px-2.5 py-2 font-mono font-medium text-foreground">
                  {row.tool || "—"}
                  <span className="mt-0.5 block text-2xs font-normal text-muted-foreground">{row.source_db}</span>
                </td>
                <td className="px-2.5 py-2 font-mono text-xs">
                  <div className="break-all text-foreground">{row.command_id || row.id}</div>
                  {row.command_id && <div className="mt-0.5 break-all text-2xs text-muted-foreground">{row.id}</div>}
                </td>
                <td className="px-2.5 py-2">
                  <span
                    className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-2xs font-medium ${
                      unknown
                        ? "bg-warning/15 text-foreground ring-1 ring-warning/40"
                        : "bg-secondary text-secondary-foreground"
                    }`}
                  >
                    {unknown ? <IconAlertTriangle size={12} aria-hidden /> : <IconCheck size={12} aria-hidden />}
                    {row.status}
                  </span>
                </td>
                <td className="px-2.5 py-2 font-mono text-xs text-muted-foreground">
                  {row.spatial_cursor
                    ? `ep ${row.spatial_cursor.epoch ?? "—"} · rev ${row.spatial_cursor.revision ?? "—"}`
                    : "—"}
                </td>
                <td className="px-2.5 py-2 font-mono text-xs text-muted-foreground">
                  {typeof row.latency_ms === "number" ? `${row.latency_ms.toFixed(1)} ms` : "—"}
                </td>
                <td className="px-2.5 py-2">
                  <details>
                    <summary className="cursor-pointer text-xs text-muted-foreground hover:text-foreground">Inspect</summary>
                    <RecordView value={{ request: row.request, receipt: row.receipt }} className="mt-1 max-h-48 max-w-md" />
                  </details>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

export function Diagnostics() {
  const { evo, evolutionLoading, revision, trainingLogs, host } = useWorkspace()
  const [params, setParams] = useSearchParams()
  const [modelFilter, setModelFilter] = useState("all")
  const [copiedBundle, setCopiedBundle] = useState(false)
  const persisted = useRead<{ llm_calls: ModelCall[]; journal_entries: PersistedJournalRow[] }>(
    "diagnostics/traces",
    revision,
    0,
    undefined,
    { staleTime: 20_000 }
  )
  const runs = (evo?.executed_runs ?? []) as DiagnosticRun[]
  const liveCalls = [...((evo?.llm_calls ?? []) as ModelCall[])]
  const pending = evo?.pending_llm_call as ModelCall | undefined
  if (pending && !liveCalls.some((item) => item.call_id === pending.call_id)) liveCalls.push(pending)
  const persistedCalls = persisted?.data?.llm_calls ?? []
  const calls: (ModelCall & { key: string })[] = [
    ...persistedCalls.map((item, idx) => ({ ...item, key: `p-${idx}-${item.call_id}` })),
    ...liveCalls.map((item) => ({ ...item, key: `live-${item.call_id}` })),
  ]
  const filteredCalls = calls.filter((item) => {
    if (modelFilter === "all") return true
    if (modelFilter === "errors") return Boolean(item.status && !/ok|success|pass|running/i.test(item.status))
    if (modelFilter === "live") return !item.persisted
    return item.origin === modelFilter
  })
  const errorCallsCount = calls.filter((item) => Boolean(item.status && !/ok|success|pass|running/i.test(item.status))).length
  const origins = [...new Set(calls.map((c) => c.origin).filter(Boolean) as string[])]
  const journalRows = persisted?.data?.journal_entries ?? []
  const defaultTab = runs.length ? "runs" : calls.length ? "model" : journalRows.length ? "journal" : "events"
  const rawTab = params.has("model") ? "model" : params.get("tab")
  const tab = rawTab === "runs" || rawTab === "model" || rawTab === "events" || rawTab === "journal" ? rawTab : defaultTab
  const runId = params.get("run")
  const modelId = params.get("model")
  const run = runId ? runs.find((item) => String(item.run_index) === runId) : runs.at(-1)
  const model = modelId
    ? calls.find((item) => item.key === modelId || String(item.call_id) === modelId)
    : filteredCalls.at(-1) ?? calls.at(-1)

  async function copyTraceBundle() {
    const bundle = {
      task_id: evo?.task_id ?? null,
      evidence_source: host?.evidence_source ?? null,
      phase: evo?.phase ?? null,
      selected_run: run ?? null,
      selected_model_meta: model
        ? {
            call_id: model.call_id,
            origin: model.origin,
            status: model.status,
            provider: model.provider,
            model: model.model,
            wall_s: model.wall_s,
            prompt_chars: model.prompt_chars,
            response_chars: model.response_chars,
            recorded_utc: model.recorded_utc,
          }
        : null,
      journal_entries: journalRows.slice(0, 20),
      recent_events: trainingLogs.slice(-40),
    }
    try {
      await navigator.clipboard.writeText(JSON.stringify(bundle, null, 2))
      setCopiedBundle(true)
      setTimeout(() => setCopiedBundle(false), 1500)
    } catch {}
  }

  if (!evo && evolutionLoading) return <LoadingState label="Loading diagnostics" />
  return (
    <>
      <h1 className="sr-only">Diagnostics</h1>
      <section className="min-w-0 space-y-2">
        <Tabs value={tab} onValueChange={(value) => setParams(value === "model" ? { model: "" } : { tab: value })}>
          <div className="flex flex-wrap items-center gap-1.5">
            <TabsList className="h-7">
              <TabsTrigger value="runs" className="text-xs">
                Executions{runs.length ? ` (${runs.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="model" className="text-xs">
                Model calls{calls.length ? ` (${calls.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="journal" className="text-xs">
                Intent journal{journalRows.length ? ` (${journalRows.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="events" className="text-xs">
                Events{trainingLogs.length ? ` (${trainingLogs.length})` : ""}
              </TabsTrigger>
            </TabsList>
            {tab === "runs" && (
              <ItemSwitcher value={run ? String(run.run_index) : ""} onValueChange={(value) => setParams({ run: value })} disabled={!runs.length}
                label="Execution snapshot" className="h-7 min-w-48 flex-1 font-mono text-xs" placeholder="No current-session executions"
                options={[...runs].reverse().map(item => ({ value: String(item.run_index), label: `#${item.run_index} · ${item.label || item.stage}` }))}
              />
            )}
            {tab === "model" && (
              <ItemSwitcher value={model ? model.key : ""} onValueChange={(value) => setParams({ model: value })} disabled={!filteredCalls.length}
                label="Model exchange" className="h-7 min-w-48 flex-1 font-mono text-xs" placeholder="No matching model calls"
                options={[...filteredCalls].reverse().map(item => ({
                  value: item.key,
                  label: [
                    item.persisted ? (item.recorded_utc?.slice(0, 19).replace("T", " ") || "trace") : "live",
                    `#${item.call_id}`,
                    item.origin,
                    item.status,
                    typeof item.wall_s === "number" ? `${item.wall_s.toFixed(1)}s` : null,
                  ].filter(Boolean).join(" · "),
                }))}
              />
            )}
            <Button
              type="button"
              size="xs"
              variant="outline"
              className="ml-auto"
              title="Copy correlated JSON debug trace bundle"
              onClick={() => void copyTraceBundle()}
            >
              {copiedBundle ? <IconCheck size={12} /> : <IconCopy size={12} />}
              {copiedBundle ? "Copied trace" : "Copy trace"}
            </Button>
          </div>

          <TabsContent value="runs" className="mt-2 space-y-2">
            {run ? (
              <>
                <p className="muted wrap-anywhere font-mono">
                  {[run.stage, run.status, run.source_sha256?.slice(0, 12)].filter(Boolean).join(" · ")}
                </p>
                <CopyRecord key={run.run_index} label="Executed Python" text={run.source} lang="python" className="max-h-[calc(100dvh-13rem)]" />
                <details className="text-xs">
                  <summary className="text-muted-foreground">Tool calls ({run.methods?.length ?? 0})</summary>
                  <RecordView value={run.methods ?? []} className="mt-1 max-h-56" />
                </details>
                <IntentJournal entries={run.journal_entries} />
              </>
            ) : (
              <EmptyState
                message="No execution recorded in this live session."
                hint={
                  calls.length || journalRows.length
                    ? `Persisted history loaded: ${calls.length} model calls in workspace/traces/llm_calls.jsonl and ${journalRows.length} SQLite intent-journal rows.`
                    : "Start a run in Train or replay a skill to inspect execution traces."
                }
              />
            )}
          </TabsContent>

          <TabsContent value="model" className="mt-2 space-y-2">
            {calls.length > 0 && (
              <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filter model calls">
                {[
                  { id: "all", label: `All (${calls.length})` },
                  ...(liveCalls.length ? [{ id: "live", label: `Live (${liveCalls.length})` }] : []),
                  ...(errorCallsCount ? [{ id: "errors", label: `Errors (${errorCallsCount})` }] : []),
                  ...origins.slice(0, 5).map((origin) => ({ id: origin, label: origin })),
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={modelFilter === opt.id}
                    onClick={() => setModelFilter(opt.id)}
                    className={`rounded px-1.5 py-0.5 font-mono text-2xs transition-colors ${
                      modelFilter === opt.id
                        ? "bg-primary text-primary-foreground font-medium"
                        : opt.id === "errors"
                          ? "bg-destructive/15 text-destructive ring-1 ring-destructive/30"
                          : "bg-muted text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            )}
            {model ? (
              <>
                <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground tabular-nums">
                  {model.persisted ? <span className="tag">persisted trace</span> : <span className="tag">live session</span>}
                  {model.status && (
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-2xs font-medium ${
                        !/ok|success|pass|running/i.test(model.status)
                          ? "bg-destructive/15 text-destructive ring-1 ring-destructive/30"
                          : model.status === "running"
                            ? "bg-info/15 text-foreground ring-1 ring-info/30"
                            : "bg-secondary text-secondary-foreground"
                      }`}
                    >
                      {model.status}
                    </span>
                  )}
                  <span className="font-mono">
                    {[
                      model.provider && agentLabel(model.provider),
                      model.model,
                      model.reasoning_effort,
                      model.origin,
                      typeof model.wall_s === "number" ? `${model.wall_s.toFixed(1)}s` : null,
                      typeof model.prompt_chars === "number" ? `in ${model.prompt_chars.toLocaleString()}c` : null,
                      typeof model.response_chars === "number" ? `out ${model.response_chars.toLocaleString()}c` : null,
                      model.recorded_utc,
                    ].filter(Boolean).join(" · ")}
                  </span>
                </div>
                <div className="grid gap-2 lg:grid-cols-2">
                  <CopyRecord key={`prompt-${model.key}`} label="Prompt" text={model.prompt} className="max-h-[calc(100dvh-13.5rem)]" />
                  <CopyRecord key={`response-${model.key}`} label="Response" text={model.raw_response} lang="fenced" className="max-h-[calc(100dvh-13.5rem)]" />
                </div>
              </>
            ) : (
              <EmptyState message="No model exchange recorded." />
            )}
          </TabsContent>

          <TabsContent value="journal" className="mt-2">
            <PersistedJournalTable rows={journalRows} />
          </TabsContent>

          <TabsContent value="events" className="mt-2">
            <EventLogView events={trainingLogs} searchable />
          </TabsContent>
        </Tabs>
      </section>
    </>
  )
}

interface AuditRecord {
  recorded_utc?: string
  git_sha?: string
  suite?: string
  evidence_source?: string
  passed?: number
  total?: number
  accuracy?: number
  p50_ms?: number
  p95_ms?: number
  duplicate_non_idempotent?: number
  unreconciled_unknown?: number
  bottleneck_tool?: string | null
  hard_check_timings_ms?: Record<string, number>
  optimization_hints?: string[]
  decision?: { accepted?: boolean; reason_code?: string; detail?: string }
}

export function Governance() {
  const { host, revision: hostRevision } = useWorkspace()
  const [revision, refresh] = useState(0)
  const result = useRead<{
    manifest: unknown
    records: AuditRecord[]
    journal_entries?: PersistedJournalRow[]
    mcp_safety?: McpSafetySummary | null
  }>("audit/ledger", revision + hostRevision, 0, undefined, { staleTime: 20_000 })
  const capability = host?.capability_check
  const discovered = capability?.discovered
  const rows = result?.data?.records
  const journalRows = result?.data?.journal_entries ?? []
  const mcpSafety = result?.data?.mcp_safety
  const unknownCount = journalRows.filter((row) => /unknown|pending|timeout|unreconciled/i.test(row.status)).length

  return (
    <>
      <h1 className="sr-only">Governance</h1>
      <section className="min-w-0 space-y-2">
        {result?.error && <p role="alert" className="notice notice-error">{result.error}</p>}
        <Tabs defaultValue="journal">
          <div className="flex flex-wrap items-center gap-1.5">
            <TabsList className="h-7">
              <TabsTrigger value="journal" className="text-xs">
                Intent journal{journalRows.length ? ` (${journalRows.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="manifest" className="text-xs">
                Ownership &amp; contract
              </TabsTrigger>
              <TabsTrigger value="ledger" className="text-xs">
                Audit ledger{rows?.length ? ` (${rows.length})` : ""}
              </TabsTrigger>
            </TabsList>
            <div className="ml-auto flex items-center gap-1.5">
              {host?.evidence_source && <span className="tag">{host.evidence_source}</span>}
              {capability && <span className="tag">{capability.status.replaceAll("_", " ")}</span>}
              <Button size="icon-xs" variant="ghost" aria-label="Refresh ledger" title="Refresh" onClick={() => refresh((v) => v + 1)}>
                <IconRefresh size={13} />
              </Button>
            </div>
          </div>

          <TabsContent value="journal" className="mt-2 space-y-3">
            {!result ? (
              <LoadingState label="Loading transactional ledger" />
            ) : (
              <>
                <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4 text-xs tabular-nums">
                  <div className="rounded-lg border bg-card px-3 py-2">
                    <div className="text-2xs text-muted-foreground">Journaled non-idempotent tools</div>
                    <div className="mt-0.5 flex items-center gap-1.5 font-mono text-sm font-semibold text-foreground">
                      <IconLock size={14} className="text-warning" aria-hidden />
                      {mcpSafety ? mcpSafety.journaled_tools.length : "—"}
                    </div>
                    <div className="mt-0.5 truncate font-mono text-2xs text-muted-foreground">
                      {mcpSafety?.journaled_tools.join(", ") || "None discovered"}
                    </div>
                  </div>
                  <div className="rounded-lg border bg-card px-3 py-2">
                    <div className="text-2xs text-muted-foreground">SQLite WAL intent records</div>
                    <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">{journalRows.length}</div>
                    <div className="mt-0.5 text-2xs text-muted-foreground">
                      {unknownCount > 0 ? `${unknownCount} unknown receipt(s) captured` : "All receipts confirmed"}
                    </div>
                  </div>
                  <div className="rounded-lg border bg-card px-3 py-2">
                    <div className="text-2xs text-muted-foreground">Live MCP tool contract</div>
                    <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">
                      {mcpSafety ? `${mcpSafety.total_tools} tools` : "—"}
                    </div>
                    <div className="mt-0.5 truncate font-mono text-2xs text-muted-foreground">
                      {mcpSafety ? `sha256 ${mcpSafety.tools_sha256.slice(0, 12)}` : "Not connected"}
                    </div>
                  </div>
                  <div className="rounded-lg border bg-card px-3 py-2">
                    <div className="text-2xs text-muted-foreground">Reconciliation policy</div>
                    <div className="mt-0.5 flex items-center gap-1 font-medium text-sm text-foreground">
                      <IconShieldCheck size={14} className="text-primary" aria-hidden />
                      Query-first
                    </div>
                    <div className="mt-0.5 text-2xs text-muted-foreground">Blind retry blocked on unknown ack</div>
                  </div>
                </div>

                <PersistedJournalTable rows={journalRows} />
              </>
            )}
          </TabsContent>

          <TabsContent value="manifest" className="mt-2 space-y-3">
            {discovered ? (
              <div className="space-y-3 rounded-lg border bg-card p-3 text-xs">
                <dl className="grid gap-x-4 gap-y-2 sm:grid-cols-2 lg:grid-cols-4">
                  {Object.entries({
                    "Execution authority": discovered.execution_authority,
                    "Perception owner": discovered.perception_owner,
                    "Policy governance": "SIRA AST + SQLite WAL",
                    "MCP tools SHA-256": mcpSafety?.tools_sha256.slice(0, 16) || discovered.sdk_contract_sha256?.slice(0, 16),
                  }).map(([label, value]) => (
                    <div key={label}>
                      <dt className="text-2xs text-muted-foreground">{label}</dt>
                      <dd className="mt-0.5 break-all font-mono text-foreground">{value || "—"}</dd>
                    </div>
                  ))}
                </dl>

                {mcpSafety && (
                  <div className="space-y-1.5 border-t pt-2.5">
                    <div className="text-2xs font-medium text-muted-foreground">
                      Discovered MCP tools ({mcpSafety.total_tools}) · {mcpSafety.journaled_tools.length} journaled ·{" "}
                      {mcpSafety.actuation_tools.length} actuation · {mcpSafety.read_only_tools.length} read-only
                    </div>
                    <ul className="flex flex-wrap gap-1">
                      {mcpSafety.tools.map((t) => (
                        <li
                          key={t.name}
                          className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-2xs ${
                            t.journaled
                              ? "bg-warning/15 text-foreground ring-1 ring-warning/40"
                              : t.read_only
                                ? "bg-muted text-muted-foreground"
                                : "bg-secondary text-secondary-foreground"
                          }`}
                          title={t.description || t.name}
                        >
                          {t.journaled && <IconLock size={11} aria-hidden />}
                          {t.name}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                <details className="border-t pt-2">
                  <summary className="cursor-pointer text-2xs text-muted-foreground hover:text-foreground">
                    Host capability methods ({discovered.allowed_methods.length}) · SDK {discovered.sdk_version}
                  </summary>
                  <ul className="mt-1.5 flex flex-wrap gap-1">
                    {discovered.allowed_methods.map((method) => (
                      <li key={method} className="tag font-mono">
                        {method}
                      </li>
                    ))}
                  </ul>
                </details>
              </div>
            ) : (
              <EmptyState message="No capability contract discovered." />
            )}
            {Boolean(capability?.missing_methods?.length) && (
              <p className="muted">Missing: {capability?.missing_methods?.join(", ")}</p>
            )}
            {!result ? (
              <LoadingState label="Loading host manifest" />
            ) : result.data?.manifest == null ? (
              !result.error && <EmptyState compact message="No host manifest." />
            ) : (
              <details className="rounded-lg border bg-card px-3 py-2 text-xs">
                <summary className="cursor-pointer font-medium text-muted-foreground hover:text-foreground">
                  Raw embodiment manifest JSON
                </summary>
                <RecordView value={result.data.manifest} className="mt-2 max-h-[calc(100dvh-18rem)]" />
              </details>
            )}
          </TabsContent>

          <TabsContent value="ledger" className="mt-2">
            {rows?.length ? (
              <div className="overflow-x-auto rounded-lg border bg-card">
                <table className="w-full text-left text-xs tabular-nums">
                  <thead className="bg-muted/70 text-muted-foreground">
                    <tr>
                      {["UTC", "Git SHA", "Suite", "Accuracy", "p95 (ms)", "Safety (dup/unk)", "Bottleneck", "Decision"].map((label) => (
                        <th key={label} scope="col" className="px-2.5 py-1.5 font-medium">
                          {label}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {[...rows].reverse().map((row, index) => {
                      const safetyIssue = (row.duplicate_non_idempotent ?? 0) > 0 || (row.unreconciled_unknown ?? 0) > 0
                      const hasTimings = Boolean(row.hard_check_timings_ms && Object.keys(row.hard_check_timings_ms).length)
                      const hasHints = Boolean(row.optimization_hints?.length)
                      return (
                        <tr key={index} className="border-t align-top">
                          <td className="px-2.5 py-1.5 font-mono">{row.recorded_utc || "—"}</td>
                          <td className="px-2.5 py-1.5">
                            <code title={row.git_sha}>{row.git_sha?.slice(0, 10) || "—"}</code>
                          </td>
                          <td className="px-2.5 py-1.5">
                            <div>{row.suite || "—"}</div>
                            {row.evidence_source && <EvidenceBadge source={row.evidence_source} compact className="mt-0.5" />}
                          </td>
                          <td className="px-2.5 py-1.5 font-mono">
                            {row.passed != null && row.total != null ? `${row.passed}/${row.total}` : "—"}
                            {row.accuracy != null && ` (${Math.round(row.accuracy * 100)}%)`}
                          </td>
                          <td className="px-2.5 py-1.5 font-mono">{row.p95_ms?.toFixed(1) ?? "—"}</td>
                          <td className="px-2.5 py-1.5 font-mono">
                            {row.duplicate_non_idempotent != null || row.unreconciled_unknown != null ? (
                              <span
                                className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-2xs font-medium ${
                                  safetyIssue
                                    ? "bg-destructive/15 text-destructive ring-1 ring-destructive/30"
                                    : "bg-success/15 text-foreground ring-1 ring-success/30"
                                }`}
                              >
                                {row.duplicate_non_idempotent ?? 0} / {row.unreconciled_unknown ?? 0}
                              </span>
                            ) : (
                              "—"
                            )}
                          </td>
                          <td className="px-2.5 py-1.5 font-mono text-2xs text-muted-foreground">
                            {row.bottleneck_tool || "—"}
                          </td>
                          <td className="px-2.5 py-1.5">
                            <span className="tag">{row.decision?.reason_code || "—"}</span>
                            {row.decision?.detail && <p className="muted mt-0.5">{row.decision.detail}</p>}
                            {(hasTimings || hasHints) && (
                              <details className="mt-1">
                                <summary className="cursor-pointer text-2xs text-muted-foreground hover:text-foreground">
                                  Timings &amp; hints
                                </summary>
                                <div className="mt-1 space-y-1">
                                  {hasTimings && (
                                    <div className="flex flex-wrap gap-1 font-mono text-2xs text-muted-foreground">
                                      {Object.entries(row.hard_check_timings_ms!).map(([k, v]) => (
                                        <span key={k} className="tag font-mono">
                                          {k}: {typeof v === "number" ? `${v.toFixed(1)}ms` : String(v)}
                                        </span>
                                      ))}
                                    </div>
                                  )}
                                  {hasHints && (
                                    <ul className="list-disc pl-4 text-2xs text-muted-foreground">
                                      {row.optimization_hints!.map((hint, hi) => (
                                        <li key={hi}>{hint}</li>
                                      ))}
                                    </ul>
                                  )}
                                </div>
                              </details>
                            )}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              rows ? <EmptyState message="No audit records." /> : !result && <LoadingState label="Loading audit ledger" />
            )}
          </TabsContent>
        </Tabs>
      </section>
    </>
  )
}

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
  traxReconciliationRequired?: boolean
  traxRequiresReconciliation?: boolean
}
function classifyTool(annotations?: unknown) {
  const ann = (annotations && typeof annotations === "object" ? annotations : {}) as ToolAnnotations
  const readOnly = Boolean(ann.readOnlyHint)
  const idempotent = ann.idempotentHint !== false
  const destructive = Boolean(ann.destructiveHint)
  const journaled = Boolean(ann.traxReconciliationRequired || ann.traxRequiresReconciliation || !idempotent || destructive)
  return { readOnly, idempotent, destructive, journaled }
}

interface Catalog {
  catalog_id?: string | null
  endpoint_label?: string
  server_info?: { name?: string; evidence_source?: string; execution_authority?: string; perception_owner?: string } | null
  tools?: { name: string; description?: string; inputSchema?: ToolSchema; annotations?: ToolAnnotations }[]
  resources?: { uri: string; name?: string }[]
  wire_log?: { method: string; t: string; ok?: boolean; latency_ms?: number; request: unknown; response: unknown; journal_id?: string }[]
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
            <img className="max-h-72 max-w-full rounded-md" src={`data:${item.mimeType};base64,${item.blob}`} alt="MCP resource preview" />
          )}
          {typeof item.blob === "string" && (!item.mimeType || !imageResourceTypes.has(item.mimeType)) && (
            <p className="muted">Binary · {item.blob.length} base64 chars</p>
          )}
        </section>
      ))}
    </div>
  )
}

export function Mcp() {
  const argsId = useId()
  const journalId = useId()
  const locked = useRef(false)
  const [tab, setTab] = useState("tools")
  const [reviewedWire, setReviewedWire] = useState(false)
  const [unconfirmed, setUnconfirmed] = useState(() => {
    try {
      return sessionStorage.getItem("trax.unconfirmed-mcp-call") === "true"
    } catch {
      return false
    }
  })
  function recordUnconfirmed(value: boolean) {
    setUnconfirmed(value)
    setReviewedWire(false)
    try {
      if (value) sessionStorage.setItem("trax.unconfirmed-mcp-call", "true")
      else sessionStorage.removeItem("trax.unconfirmed-mcp-call")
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

  // Read-only auto-discovery on first visit when catalog has not been populated yet.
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
  const visibleTools = (data?.tools ?? []).filter(item =>
    item.name === selection || (item.name + " " + (item.description || "")).toLowerCase().includes(filter.toLowerCase())
  )

  if (!data && !saved) return <LoadingState label="Loading MCP inspector" />
  return (
    <>
      <h1 className="sr-only">MCP inspector</h1>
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
              {data?.endpoint_label && <span className="muted font-mono truncate max-w-60">{data.endpoint_label}</span>}
              <ItemSwitcher value={transport} onValueChange={setTransport} disabled={pending || unconfirmed}
                label="MCP connection" className="h-7 w-40 text-xs"
                options={[{value: "auto", label: "Configured"}, {value: "active", label: "Active host"}]}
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
                    <ul
                      aria-label="Discovered MCP tools"
                      className="max-h-[calc(100dvh-10.5rem)] divide-y overflow-y-auto rounded-lg border bg-card"
                    >
                      {visibleTools.map((item) => {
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
                  ) : (
                    <EmptyState compact message="No matching tools.">
                      <Button size="xs" variant="outline" onClick={() => setFilter("")}>
                        Clear filter
                      </Button>
                    </EmptyState>
                  )}
                </div>

                <div className="min-w-0 space-y-2">
                  {tool ? (() => {
                    const cls = classifyTool(tool.annotations)
                    return (
                      <>
                        <div className="rounded-lg border bg-card p-3 space-y-2">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <h2 className="font-mono text-sm font-semibold text-foreground">{tool.name}</h2>
                            <div className="flex flex-wrap items-center gap-1 text-2xs">
                              {cls.journaled && (
                                <span className="inline-flex items-center gap-1 rounded bg-warning/20 px-1.5 py-0.5 font-medium text-foreground ring-1 ring-warning/40">
                                  <IconLock size={11} aria-hidden />
                                  SQLite intent journal · query-first reconcile
                                </span>
                              )}
                              {cls.destructive && <span className="tag">destructive</span>}
                              <span className="tag">{cls.readOnly ? "read-only" : "actuation"}</span>
                              <span className="tag">{cls.idempotent ? "idempotent" : "non-idempotent"}</span>
                            </div>
                          </div>
                          {tool.description && <p className="text-xs text-muted-foreground">{tool.description}</p>}

                          <div className="space-y-1.5 pt-1">
                            <label htmlFor={argsId} className="block text-xs font-medium text-muted-foreground">
                              JSON arguments
                            </label>
                            <Textarea
                              id={argsId}
                              value={args}
                              onChange={(e) => setArgs(e.target.value)}
                              rows={6}
                              className="border-0 bg-muted font-mono text-xs"
                            />
                            <div className="flex flex-wrap items-center gap-2 pt-0.5">
                              <div className="flex items-center gap-1.5">
                                <Checkbox id={journalId} checked={journal} onCheckedChange={(value) => setJournal(value === true)} />
                                <label htmlFor={journalId} className="text-xs">
                                  Execution journal{cls.journaled ? " (required for non-idempotent)" : ""}
                                </label>
                              </div>
                              <Button size="xs" className="ml-auto" disabled={pending || unconfirmed} onClick={callTool}>
                                Call tool
                              </Button>
                            </div>
                          </div>
                        </div>

                        <details className="rounded-lg border bg-card px-3 py-2 text-xs" open>
                          <summary className="cursor-pointer font-medium text-muted-foreground hover:text-foreground">
                            Input schema &amp; MCP annotations
                          </summary>
                          <RecordView value={{ inputSchema: tool.inputSchema, annotations: tool.annotations }} className="mt-2 max-h-64" />
                        </details>
                      </>
                    )
                  })() : (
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
                  const slow = typeof entry.latency_ms === "number" && entry.latency_ms >= 250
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
                          <span
                            className={`rounded px-1.5 py-0.5 text-2xs ${
                              slow
                                ? "bg-warning/15 font-medium text-foreground ring-1 ring-warning/35"
                                : "text-muted-foreground"
                            }`}
                          >
                            {entry.latency_ms.toFixed(1)} ms
                          </span>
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

interface Suite {
  label: string
  tasks: { task_key: string; language: string; scores: Record<string, TaskScore> }[]
  methods: string[]
  method_labels: Record<string, string>
  default_left: string
  default_right: string
}
interface TaskScore {
  passed?: number | null
  total?: number | null
  pass_rate?: number | null
  has_policy?: boolean
}
interface ArchivedPolicy {
  label: string
  source?: string
  file?: string
  source_sha256?: string
  lines?: number
  task_score?: TaskScore
  ast_check?: { compliant?: boolean } | null
}
function scoreLabel(score?: TaskScore) {
  return score?.passed != null && score.total != null ? `${score.passed}/${score.total}` : "—"
}
interface Comparison {
  evidence_source: string
  task_language: string
  unified_diff?: string
  left: ArchivedPolicy
  right: ArchivedPolicy
}

function scoreRate(score?: TaskScore): number | null {
  if (!score) return null
  if (typeof score.pass_rate === "number") return score.pass_rate
  if (typeof score.passed === "number" && typeof score.total === "number" && score.total > 0) {
    return score.passed / score.total
  }
  return null
}

function pickDefaultTask(suite?: Suite, left?: string, right?: string) {
  if (!suite?.tasks.length) return ""
  let best = suite.tasks[0].task_key
  let bestDelta = -Infinity
  for (const task of suite.tasks) {
    const l = left ? scoreRate(task.scores?.[left]) : null
    const r = right ? scoreRate(task.scores?.[right]) : null
    if (l !== null && r !== null) {
      const delta = l - r
      if (delta > bestDelta) {
        bestDelta = delta
        best = task.task_key
      }
    }
  }
  return best
}

function BenchmarkComparator({ catalog, initialSuite = "" }: { catalog: Record<string, Suite>; initialSuite?: string }) {
  const { command, pending } = useWorkspace()
  const navigate = useNavigate()
  const defaultSuiteKey =
    (initialSuite && catalog[initialSuite] ? initialSuite : "") ||
    (catalog.libero_spatial ? "libero_spatial" : Object.keys(catalog)[0] || "")
  const [query, setQuery] = useState({ suite: defaultSuiteKey, task: "", left: "", right: "" })
  const activeSuiteKey = query.suite && catalog[query.suite] ? query.suite : defaultSuiteKey
  const suite = catalog[activeSuiteKey]
  const resolvedLeft =
    query.left ||
    (suite?.methods.includes(suite.default_left) ? suite.default_left : suite?.methods[0]) ||
    ""
  const resolvedRight =
    query.right ||
    (suite?.methods.includes(suite.default_right) ? suite.default_right : suite?.methods[1] ?? suite?.methods[0]) ||
    ""
  const resolvedTask = query.task || pickDefaultTask(suite, resolvedLeft, resolvedRight)
  const selection = {
    suite: activeSuiteKey,
    task: resolvedTask,
    left: resolvedLeft,
    right: resolvedRight,
  }
  const ready = Boolean(suite && selection.task && selection.left && selection.right)
  const result = useRead<Comparison>(
    ready ? "compare/policy?" + new URLSearchParams(selection) : null,
    0,
    0,
    undefined,
    { staleTime: 300_000, keepPrevious: true }
  )
  const choices = [
    { key: "suite", label: "Suite", values: Object.entries(catalog).map(([key, item]) => [key, item.label]) },
    { key: "task", label: "Task", values: suite?.tasks.map((item) => [item.task_key, item.language || item.task_key]) },
    { key: "left", label: "Method A", values: suite?.methods.map((method) => [method, suite.method_labels[method] || method]) },
    { key: "right", label: "Method B", values: suite?.methods.map((method) => [method, suite.method_labels[method] || method]) },
  ] as const

  return (
    <div className="space-y-2.5">
      <div className="grid gap-1.5 sm:grid-cols-2 lg:grid-cols-4">
        {choices.map(({ key, label, values }) => (
          <ItemSwitcher
            key={key}
            value={selection[key]}
            disabled={!values?.length}
            onValueChange={(value) =>
              setQuery((current) =>
                key === "suite" ? { suite: value, task: "", left: "", right: "" } : { ...current, suite: activeSuiteKey, [key]: value }
              )
            }
            label={label} className="h-7 w-full min-w-0 text-xs" placeholder={label}
            options={(values ?? []).map(([value, label]) => ({ value, label }))}
          />
        ))}
      </div>

      {suite && (
        <details className="rounded-lg border bg-card px-3 py-2" open>
          <summary className="cursor-pointer text-xs font-medium">
            Task scores ({suite.tasks.length}) · click any cell to compare policy code
          </summary>
          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-xs tabular-nums">
              <thead>
                <tr className="text-muted-foreground">
                  <th scope="col" className="px-2 py-1 text-left font-medium">
                    Task
                  </th>
                  {suite.methods.map((method) => (
                    <th key={method} scope="col" className="px-2 py-1 font-medium">
                      {suite.method_labels[method] || method}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {suite.tasks.map((task) => (
                  <tr key={task.task_key} className={`border-t ${selection.task === task.task_key ? "bg-accent/40" : ""}`}>
                    <th scope="row" className="px-2 py-1 text-left font-mono" title={task.language}>
                      {task.task_key}
                    </th>
                    {suite.methods.map((method) => {
                      const score = task.scores?.[method]
                      const selected = selection.task === task.task_key && selection.left === method
                      return (
                        <td key={method} className="p-0.5 text-center">
                          <Button
                            size="xs"
                            variant={selected ? "default" : "outline"}
                            aria-label={`Compare ${task.task_key} using ${suite.method_labels[method] || method}`}
                            aria-pressed={selected}
                            onClick={() =>
                              setQuery((current) => ({
                                ...current,
                                suite: activeSuiteKey,
                                task: task.task_key,
                                left: method,
                                right:
                                  method === selection.right
                                    ? selection.left !== method
                                      ? selection.left
                                      : suite.methods.find((other) => other !== method) || method
                                    : selection.right,
                              }))
                            }
                          >
                            {scoreLabel(score)}
                          </Button>
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}

      {result?.error && <p role="alert" className="notice notice-error">{result.error}</p>}
      {ready && !result && <LoadingState label="Loading benchmarks" />}
      {result?.data && (
        <Tabs defaultValue="compare">
          <div className="flex flex-wrap items-center gap-2">
            <TabsList className="h-7">
              <TabsTrigger value="compare" className="text-xs">
                Sources
              </TabsTrigger>
              <TabsTrigger value="diff" className="text-xs">
                Diff
              </TabsTrigger>
            </TabsList>
            <span className="muted truncate">
              {result.data.task_language} · {result.data.evidence_source}
            </span>
            {activeSuiteKey === "robosuite_v4" && selection.task && (
              <div className="ml-auto flex flex-wrap items-center gap-1.5">
                <Button
                  size="xs"
                  disabled={pending}
                  onClick={async () => {
                    const liveMethod = ["craft_full", "strong_zeroshot", "aspire_protocol"].includes(selection.left)
                      ? selection.left
                      : "craft_full"
                    await command("embodiment/switch", { target_id: "mujoco_robosuite", task_id: selection.task, seed: 11 })
                    navigate("/skills/" + encodeURIComponent(`archive:robosuite/${selection.task}_${liveMethod}.py`))
                  }}
                >
                  <IconPlayerPlay size={12} />
                  Run {selection.task} Live in 3D
                </Button>
                <Button
                  size="xs"
                  variant="outline"
                  disabled={pending}
                  onClick={async () => {
                    await command("embodiment/switch", { target_id: "mujoco_robosuite", task_id: selection.task, seed: 11 })
                    navigate("/train")
                  }}
                >
                  Train {selection.task}
                </Button>
              </div>
            )}
          </div>
          <TabsContent value="compare" className="mt-2 grid gap-2 lg:grid-cols-2">
            {[result.data.left, result.data.right].map((policy, index) => (
              <section key={index} className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
                  <strong className="font-medium">
                    {policy.label} · {scoreLabel(policy.task_score)}
                  </strong>
                  {policy.file && (
                    <span className="muted font-mono">
                      {policy.lines}L{policy.source_sha256 ? ` · ${policy.source_sha256.slice(0, 10)}` : ""}
                    </span>
                  )}
                </div>
                <RecordView
                  value={policy.source || "Policy unavailable."}
                  lang={policy.source ? "python" : "plain"}
                  className="max-h-[calc(100dvh-15rem)]"
                />
              </section>
            ))}
          </TabsContent>
          <TabsContent value="diff" className="mt-2">
            {result.data.unified_diff ? (
              <RecordView value={result.data.unified_diff} lang="diff" className="max-h-[calc(100dvh-14rem)]" />
            ) : (
              <EmptyState message="No differences." />
            )}
          </TabsContent>
        </Tabs>
      )}
    </div>
  )
}

interface CoverageRow {
  family: string
  platform: string
  domain: string
  evidence_source: string
  rax_scope: string
  trax_status: string
  trax_result: string
  action_type: string
  action_target: string
}

function Coverage({ rows, active, onSelect }: { rows: CoverageRow[]; active: string; onSelect: (row: CoverageRow) => void }) {
  const [domain, setDomain] = useState("all")
  const filters = [
    { id: "all", label: "All" },
    { id: "simulation", label: "Simulation" },
    { id: "physical", label: "Physical" },
  ]
  const visible = rows.filter((row) => domain === "all" || row.domain === domain)
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-1" role="group" aria-label="Coverage filter">
        {filters.map((filter) => (
          <Button
            key={filter.id}
            variant={domain === filter.id ? "secondary" : "ghost"}
            size="xs"
            aria-pressed={domain === filter.id}
            onClick={() => setDomain(filter.id)}
          >
            {filter.label}
          </Button>
        ))}
      </div>
      {visible.length ? (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[40rem] text-left text-xs">
            <thead className="bg-muted/70 text-muted-foreground">
              <tr>
                {["Platform", "Evidence", "Scope", "Status", "Action"].map((label) => (
                  <th scope="col" key={label} className="px-2.5 py-1.5 font-medium">
                    {label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visible.map((row, index) => (
                <tr key={index} className="border-t align-top">
                  <th scope="row" className="px-2.5 py-2 font-medium">
                    {row.family}
                    <p className="muted font-normal">{row.platform}</p>
                  </th>
                  <td className="px-2.5 py-2 font-mono text-xs">
                    {row.domain} / {row.evidence_source}
                  </td>
                  <td className="px-2.5 py-2">{row.rax_scope}</td>
                  <td className="px-2.5 py-2">
                    <span className="tag">{row.trax_status}</span>
                    <p className="muted mt-0.5">{row.trax_result}</p>
                  </td>
                  <td className="px-2.5 py-2">
                    {row.action_type === "switch" && row.action_target === active ? (
                      <span className="tag">Active</span>
                    ) : (
                      <Button size="xs" variant="outline" onClick={() => onSelect(row)}>
                        {row.action_type === "compare" ? "Compare" : row.action_type === "switch" ? "Select" : "Connect"}
                      </Button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <EmptyState message="No matching records.">{domain !== "all" && rows.length > 0 && <Button size="xs" variant="outline" onClick={() => setDomain("all")}>Clear filter</Button>}</EmptyState>
      )}
    </div>
  )
}

interface ArchiveMethod extends TaskScore {
  mid_shift_resets?: number | null
  operator_pauses?: number | null
  probe_rounds?: number | null
  label?: string
  total_trials?: number
  dev_llm_calls?: number
  dev_sim_resets?: number
  eval_llm_calls?: number
  p95_wall_s?: number
  p95_sim_wall_s?: number
  adapt_llm_calls?: number
  target_passed?: number
  target_total?: number
  shadow_passed?: number
  shadow_total?: number
  simulator_passed?: number
  simulator_total?: number
  recorded_shadow_passed?: number
  recorded_shadow_total?: number
  duplicate_non_idempotent_count?: number
  false_actuation_count?: number
}
interface ArchiveSummary {
  label: string
  evidence_source?: string | null
  report_available: boolean
  summary_by_method: Record<string, ArchiveMethod>
  paired_mcnemar_craft_vs?: Record<string, { p_value?: number }>
}

function isTraxMethod(id: string, row: ArchiveMethod) {
  const key = `${id} ${row.label || ""}`.toLowerCase()
  return id === "craft_full" || (key.includes("trax") || key.includes("sira")) || key.includes("craft full")
}

const LIVE_LEADERBOARD_SUITES: Record<string, { targetId: string; defaultSkill: string; defaultTask: string; seed?: number }> = {
  robosuite_v4: {
    targetId: "mujoco_robosuite",
    defaultSkill: "archive:robosuite/Lift_craft_full.py",
    defaultTask: "Lift",
    seed: 11,
  },
  towel_shift: {
    targetId: "mujoco_towel",
    defaultSkill: "archive:towel/v_final_evolved.py",
    defaultTask: "towel_fold_nominal",
    seed: 0,
  },
  cafebench_v2: {
    targetId: "mujoco_cafe",
    defaultSkill: "archive:cafebench/craft_full.py",
    defaultTask: "cafe_nominal_brew",
    seed: 0,
  },
}

function ArchiveSummaries() {
  const { evo, evolutionLoading, command, pending } = useWorkspace()
  const navigate = useNavigate()
  if (!evo) return evolutionLoading ? <LoadingState label="Loading benchmarks" /> : null
  const suites = Object.entries((evo.m1_archive ?? {}) as Record<string, ArchiveSummary>)
  if (!suites.length) return <EmptyState message="No benchmark archives." />
  async function launchLiveSuite(key: string, dest: "skills" | "train") {
    const cfg = LIVE_LEADERBOARD_SUITES[key]
    if (!cfg) return
    await command("embodiment/switch", { target_id: cfg.targetId, task_id: cfg.defaultTask, seed: cfg.seed ?? 0 })
    navigate(dest === "skills" ? "/skills/" + encodeURIComponent(cfg.defaultSkill) : "/train")
  }
  return (
    <div className="space-y-3">
      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-5 text-xs tabular-nums">
        {suites.map(([key, suite]) => {
          const entries = Object.entries(suite.summary_by_method)
          const traxEntry = entries.find(([id, row]) => isTraxMethod(id, row)) ?? entries[0]
          const row = traxEntry?.[1]
          const score = row ? scoreLabel({ ...row, total: row.total ?? row.total_trials }) : "—"
          const pct = row?.pass_rate != null ? `${(row.pass_rate * 100).toFixed(1)}%` : null
          const liveCfg = LIVE_LEADERBOARD_SUITES[key]
          const highlight = [
            row?.eval_llm_calls === 0 ? "0 eval LLM" : null,
            row?.duplicate_non_idempotent_count === 0 ? "0 dup" : null,
            row?.p95_wall_s != null ? `p95 ${row.p95_wall_s}s` : null,
          ]
            .filter(Boolean)
            .join(" · ")
          return (
            <div key={key} className="flex flex-col justify-between rounded-lg border bg-card px-3 py-2">
              <div>
                <div className="flex items-center justify-between gap-1">
                  <span className="truncate font-medium text-foreground">{suite.label}</span>
                  {suite.evidence_source && <span className="tag shrink-0">{suite.evidence_source}</span>}
                </div>
                <div className="mt-1 flex items-baseline gap-1.5 font-mono">
                  <span className="text-base font-semibold text-foreground">{pct ?? score}</span>
                  {pct && <span className="text-2xs text-muted-foreground">{score}</span>}
                </div>
                {highlight && <div className="mt-0.5 text-2xs text-muted-foreground">{highlight}</div>}
              </div>
              {liveCfg && (
                <div className="mt-2 flex items-center gap-1 pt-1 border-t border-border/50">
                  <Button
                    size="xs"
                    variant="secondary"
                    className="h-6 flex-1 px-2 text-2xs"
                    disabled={pending}
                    onClick={() => void launchLiveSuite(key, "skills")}
                  >
                    <IconPlayerPlay size={11} />
                    Run Live
                  </Button>
                  <Button
                    size="xs"
                    variant="ghost"
                    className="h-6 px-2 text-2xs"
                    disabled={pending}
                    onClick={() => void launchLiveSuite(key, "train")}
                  >
                    Train
                  </Button>
                </div>
              )}
            </div>
          )
        })}
      </div>

      {suites.map(([key, suite]) => (
        <details key={key} className="rounded-lg border bg-card px-3 py-2" open>
          <summary className="flex cursor-pointer flex-wrap items-center gap-2 text-xs font-semibold">
            <span>{suite.label}</span>
            {suite.evidence_source && <span className="tag font-normal">{suite.evidence_source}</span>}
            <div className="ml-auto flex items-center gap-2 font-normal" onClick={(e) => e.stopPropagation()}>
              {LIVE_LEADERBOARD_SUITES[key] && (
                <Button
                  size="xs"
                  variant="outline"
                  className="h-6 px-2 text-2xs"
                  disabled={pending}
                  onClick={() => void launchLiveSuite(key, "skills")}
                >
                  <IconPlayerPlay size={11} />
                  Open &amp; Run Live
                </Button>
              )}
              {suite.report_available && (
                <a
                  href={base + `archive-reports/${key}.html`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-primary hover:underline"
                >
                  HTML report
                </a>
              )}
            </div>
          </summary>
          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              {key === "towel_shift" && (
                <caption className="pb-2 text-left text-xs text-muted-foreground">
                  Verified cycles in one continuous shift. Cycle p95 includes failed attempts.
                </caption>
              )}
              <thead className="text-muted-foreground">
                <tr>
                  {["Method", key === "towel_shift" ? "Verified cycles" : "Passed", "Dev calls/resets", "Eval calls", "p95 (s)", "Paired p", "Notes"].map((label) => (
                    <th scope="col" className="px-2 py-1 font-medium" key={label}>
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(suite.summary_by_method).map(([id, row]) => {
                  const ours = isTraxMethod(id, row)
                  const extra = [
                    row.simulator_total == null ? "" : `Sim ${row.simulator_passed}/${row.simulator_total}`,
                    row.recorded_shadow_total == null ? "" : `Shadow ${row.recorded_shadow_passed}/${row.recorded_shadow_total}`,
                    row.target_total == null ? "" : `Target ${row.target_passed}/${row.target_total}`,
                    row.shadow_total == null ? "" : `Shadow ${row.shadow_passed}/${row.shadow_total}`,
                    row.probe_rounds == null ? "" : `${row.probe_rounds} probe rounds`,
                    row.mid_shift_resets == null ? "" : `${row.mid_shift_resets} mid-shift resets`,
                    row.operator_pauses == null ? "" : `${row.operator_pauses} operator pauses`,
                    row.adapt_llm_calls == null ? "" : `Adapt ${row.adapt_llm_calls}`,
                    row.duplicate_non_idempotent_count == null ? "" : `Dup ${row.duplicate_non_idempotent_count}`,
                    row.false_actuation_count == null ? "" : `False act ${row.false_actuation_count}`,
                  ].filter(Boolean)
                  return (
                    <tr key={id} className={`border-t align-top ${ours ? "bg-primary/5" : ""}`}>
                      <th scope="row" className={`px-2 py-1.5 ${ours ? "font-semibold text-foreground" : "font-medium"}`}>
                        {(row.label || id).replace(/\b(?:TRAX|CRAFT)\b/g, "SIRA")}
                      </th>
                      <td className={`px-2 py-1.5 font-mono ${ours ? "font-semibold text-foreground" : ""}`}>
                        {scoreLabel({ ...row, total: row.total ?? row.total_trials })}
                        {row.pass_rate != null && ` (${(row.pass_rate * 100).toFixed(1)}%)`}
                      </td>
                      <td className="px-2 py-1.5 font-mono">
                        {row.dev_llm_calls ?? "—"} / {row.dev_sim_resets ?? "—"}
                      </td>
                      <td className="px-2 py-1.5 font-mono">{row.eval_llm_calls ?? "—"}</td>
                      <td className="px-2 py-1.5 font-mono">{row.p95_wall_s ?? row.p95_sim_wall_s ?? "—"}</td>
                      <td className="px-2 py-1.5 font-mono">{suite.paired_mcnemar_craft_vs?.[id]?.p_value ?? "—"}</td>
                      <td className="px-2 py-1.5 text-muted-foreground">{extra.join(" · ") || "—"}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </details>
      ))}
    </div>
  )
}

const comparisonEvidence = [
  ["LIBERO-Spatial and Robosuite v4", "Development episodes on the same tasks, followed by held-out initial states.", "Task-specific development"],
  ["Blind LIBERO-Object", "Framework frozen before the suite. SIRA used 33 development model calls and 171 simulator resets on its ten tasks.", "Task-specific development"],
  ["CafeBench and Sim2Sim", "Known workflows used for repair, regression testing or target calibration.", "Known workflows"],
  ["RoboDojo Sweep vs ESI", "The SIRA pilot used a Sweep-trained ACT checkpoint on published layouts.", "Task-trained checkpoint"],
  ["Local RAX-Protocol adaptation", "The adapted protocol and SIRA used host state and task-specific development on LIBERO-Object.", "Local adaptation on known tasks"],
  ["Published RAX results vs SIRA", "Different observation interfaces and evaluation budgets. No shared sealed task set.", "Unmatched conditions"],
]

function UnseenTaskComparison() {
  return <div className="space-y-4 py-2">
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm tabular-nums">
        <caption className="pb-2 text-left font-medium">SIRA and RAX · unseen task families in simulation</caption>
        <thead><tr className="text-xs text-muted-foreground">
          {["Measure", "SIRA replay", "SIRA + recovery", "RAX"].map(label =>
            <th key={label} scope="col" className="px-2 py-1.5">{label}</th>)}
        </tr></thead>
        <tbody>
          <tr className="align-top"><th scope="row" className="px-2 py-2">Evidence needed</th>
            <td className="px-2 py-2">Frozen skills and sealed cases</td>
            <td className="px-2 py-2">Same skills plus frozen recovery policy</td>
            <td className="px-2 py-2">Verified RAX implementation and matched camera, goal-image and interaction budgets</td>
          </tr>
          {["Autonomous completions / assigned trials", "Human handoffs / assigned trials", "Completion time per success (p95)", "Model cost per assigned trial"].map(metric =>
            <tr key={metric}><th scope="row" className="px-2 py-1.5 font-medium">{metric}</th>
              {["replay", "recovery", "rax"].map(method =>
                <td key={method} className="px-2 py-1.5 text-muted-foreground"><span aria-hidden>—</span><span className="sr-only">Unmeasured</span></td>)}
            </tr>)}
        </tbody>
      </table>
    </div>
    <p className="max-w-prose text-xs text-muted-foreground">A dash means unmeasured. No qualifying head-to-head results yet. Report timeouts and failed trials in the completion denominator. Count all model calls, including exploration and recovery.</p>
    <details>
      <summary className="cursor-pointer py-1 text-sm font-medium">Why existing results are excluded</summary>
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <caption className="sr-only">Eligibility of the current benchmark evidence for unseen-task comparison</caption>
        <thead className="text-xs text-muted-foreground"><tr>
          <th scope="col" className="py-2 pr-4">Evidence</th><th scope="col" className="py-2 pr-4">Evaluation conditions</th><th scope="col" className="py-2">Reason excluded</th>
        </tr></thead>
        <tbody>{comparisonEvidence.map(([suite, conditions, reason]) => <tr key={suite} className="align-top">
          <th scope="row" className="py-2 pr-4 font-medium">{suite}</th>
          <td className="py-2 pr-4">{conditions}</td><td className="py-2 text-muted-foreground">{reason}</td>
        </tr>)}</tbody>
      </table>
    </div>
    </details>
    <details>
      <summary className="cursor-pointer py-1 text-sm font-medium">Evaluation protocol</summary>
      <ol className="ml-5 max-w-prose list-decimal space-y-2 py-2 text-sm text-muted-foreground">
        <li>An independent evaluator holds back entire task families and their variants. Freeze the model, prompts, skills, recovery policy and budgets before revealing the instructions. Record training and demonstration provenance for each entry.</li>
        <li>Give every method the same cases, initial states, observations, actions, scorer and wall-clock limit. Permit online correction within the declared budget. Reset learned state between episodes. Keep all assigned outcomes.</li>
        <li>Compare paired outcomes by family, with uncertainty intervals. For the two SIRA arms, count both failed replays recovered and successful replays lost. Report physical trials separately.</li>
        <li>Retire revealed cases to regression testing. Use fresh private families to evaluate any subsequent change.</li>
      </ol>
    </details>
  </div>
}

export function Benchmarks() {
  const { revision, command } = useWorkspace()
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()
  const tab = params.get("view") || "comparison"
  const setTab = (view: string) => setParams({ view })
  const [selection, select] = useState<CoverageRow>()
  const result = useRead<{
    rax_matrix: CoverageRow[]
    experiment_catalog: Record<string, Suite>
    active_id: string
    targets: Parameters<typeof HostControls>[0]["targets"]
    custom_hosts_enabled?: boolean
  }>("embodiments", revision, 0, undefined, { staleTime: 30_000 })

  // Warm default flagship policy comparison so switching to the Comparator tab is instant.
  const experimentCatalog = result?.data?.experiment_catalog
  useEffect(() => {
    if (!experimentCatalog) return
    const suiteKey = experimentCatalog.libero_spatial ? "libero_spatial" : Object.keys(experimentCatalog)[0] || ""
    const suite = experimentCatalog[suiteKey]
    if (!suite) return
    const left = (suite.methods.includes(suite.default_left) ? suite.default_left : suite.methods[0]) || ""
    const right = (suite.methods.includes(suite.default_right) ? suite.default_right : suite.methods[1] ?? suite.methods[0]) || ""
    const task = pickDefaultTask(suite, left, right)
    if (suiteKey && task && left && right) {
      prefetchRead("compare/policy?" + new URLSearchParams({ suite: suiteKey, task, left, right }), undefined, 300_000)
    }
  }, [experimentCatalog])

  return (
    <>
      <h1 className="sr-only">Benchmarks</h1>
      <section className="min-w-0 space-y-2">
        {result?.error && <p role="alert" className="notice notice-error">{result.error}</p>}
        <Tabs value={tab} onValueChange={setTab}>
          <div className="flex flex-wrap items-center gap-1.5">
            <TabsList aria-label="Benchmark views" className="h-auto max-w-full flex-wrap justify-start">
              <TabsTrigger value="comparison" className="text-xs">Unseen tasks</TabsTrigger>
              <TabsTrigger value="reviews" className="text-xs">Review rounds</TabsTrigger>
              <TabsTrigger value="coverage" className="text-xs">
                Coverage
              </TabsTrigger>
              <TabsTrigger value="archive" className="text-xs">
                Policy traces
              </TabsTrigger>
              <TabsTrigger value="summaries" className="text-xs">
                Archives
              </TabsTrigger>
              <TabsTrigger value="hosts" className="text-xs">
                Hosts
              </TabsTrigger>
            </TabsList>
            <Button asChild size="xs" variant="ghost" className="ml-auto">
              <a href={base + "benchmark_report.html"} target="_blank" rel="noopener noreferrer">
                HTML report
              </a>
            </Button>
          </div>
          <TabsContent value="comparison" className="mt-2"><UnseenTaskComparison /></TabsContent>
          <TabsContent value="reviews" className="mt-2">
            <Suspense fallback={<LoadingState label="Loading review rounds" />}><ReviewRounds /></Suspense>
          </TabsContent>
          <TabsContent value="coverage" className="mt-2">
            {result?.data ? (
              <Coverage
                rows={result.data.rax_matrix}
                active={result.data.active_id}
                onSelect={(row) => {
                  if (row.action_type === "switch") {
                    void command("embodiment/switch", { target_id: row.action_target }).then(() => navigate("/skills"))
                    return
                  }
                  select(row)
                  setTab(row.action_type === "compare" ? "archive" : "hosts")
                }}
              />
            ) : !result && (
              <LoadingState label="Loading benchmarks" />
            )}
          </TabsContent>
          <TabsContent value="archive" className="mt-2">
            {result?.data ? (
              <BenchmarkComparator
                key={selection?.action_target}
                catalog={result.data.experiment_catalog}
                initialSuite={selection?.action_type === "compare" ? selection.action_target : undefined}
              />
            ) : !result && (
              <LoadingState label="Loading benchmarks" />
            )}
          </TabsContent>
          <TabsContent value="summaries" className="mt-2">
            <ArchiveSummaries />
          </TabsContent>
          <TabsContent value="hosts" className="mt-2">
            {!result && <LoadingState label="Loading hosts" />}
            {result?.data && (
              <HostControls
                key={selection?.action_target}
                prefill={selection}
                active={result.data.active_id}
                targets={result.data.targets}
                customHostsEnabled={result.data.custom_hosts_enabled !== false}
              />
            )}
          </TabsContent>
        </Tabs>
      </section>
    </>
  )
}
