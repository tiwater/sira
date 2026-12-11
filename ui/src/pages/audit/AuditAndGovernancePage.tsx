import { useState } from "react"
import { useLocation, useSearchParams } from "react-router"
import { IconAlertTriangle, IconCheck, IconCopy, IconLock, IconRefresh, IconShieldCheck, IconTag } from "@tabler/icons-react"
import {
  BenchmarkEvalLogTable,
  PolicySemverBadge,
  RuntimeCalibrationStrip,
} from "../../components/cap-governance-widgets"
import { EmptyState } from "../../components/empty-state"
import { EventLogView } from "../../components/event-log-view"
import { EvidenceBadge } from "../../components/evidence-badge"
import { IntentJournal, type JournalEntry } from "../../components/intent-journal"
import { ItemSwitcher } from "../../components/item-switcher"
import { LoadingState } from "../../components/loading-state"
import { Button } from "../../components/ui/button"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "../../components/ui/hover-card"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../../components/ui/tabs"
import { SimpleTooltip } from "../../components/ui/tooltip"
import {
  agentLabel,
  stripWorkspacePath,
  scopedBaseUrl,
  useRead,
  type CapGovernanceSummary,
  type Evolution,
  type WorkspaceSpecItem,
} from "../../lib/api"
import { useWorkspace } from "../../workspace"
import { CopyRecord, PersistedJournalTable, RecordView, type PersistedJournalRow } from "./RecordHelpers"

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

interface OfflineRun {
  run_id: string
  task: string
  seed: number
  passed: boolean
  promotion: boolean | null
  phase: string | null
  skill_sha256: string
  receipt: string
  diagnosis: string | null
  workspace_has_stage2_receipts: boolean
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

function EvidenceRouteStrip({ evo, unknownCount }: { evo?: Evolution; unknownCount: number }) {
  const latest = evo?.iterations?.[evo.active_iter_index] ?? evo?.iterations?.at(-1)
  const path = latest?.execution?.route_path || ""
  const layer = latest?.attribution?.layer || ""
  const route = path.includes("path_0") || unknownCount > 0
    ? "Path 0 · reconcile"
    : path.includes("path_2") || layer === "infrastructure" || layer === "perception" || layer === "device"
      ? "Path 2 · stop"
      : path.includes("quarantine")
        ? "Quarantined eval"
        : path.includes("objective") || latest?.execution?.task_passed
          ? "Objective satisfied"
          : path.includes("path_1") || layer === "policy"
            ? "Path 1 · evolve on seen_dev"
            : evo?.iterations?.length
              ? "Route pending"
              : "No Stage 1 receipt yet"
  return (
    <section aria-label="Evidence route" className="flex flex-wrap items-center gap-2 rounded-lg border bg-card px-3 py-2 text-xs">
      <span className="font-medium text-foreground">{route}</span>
      {unknownCount > 0 && (
        <span className="rounded bg-warning/20 px-1.5 py-0.5 font-mono text-2xs text-foreground ring-1 ring-warning/40">
          {unknownCount} unreconciled
        </span>
      )}
      <span className="text-muted-foreground">
        Stage 1 receipts can change a skill. Stage 2 and held-out receipts cannot.
      </span>
    </section>
  )
}

export function AuditAndGovernancePage() {
  const { pathname } = useLocation()
  const { subPath } = stripWorkspacePath(pathname)
  const { evo, evolutionLoading, revision: hostRevision, trainingLogs, host } = useWorkspace()
  const [params, setParams] = useSearchParams()
  const [refreshRev, refresh] = useState(0)
  const [modelFilter, setModelFilter] = useState("all")
  const [copiedBundle, setCopiedBundle] = useState(false)

  const ledgerRead = useRead<{
    workspace?: WorkspaceSpecItem
    manifest: unknown
    records: AuditRecord[]
    journal_entries?: PersistedJournalRow[]
    llm_calls?: ModelCall[]
    mcp_safety?: McpSafetySummary | null
    cap_governance?: CapGovernanceSummary | null
  }>("audit/ledger", refreshRev + hostRevision, 0, undefined, { staleTime: 20_000 })

  const tracesRead = useRead<{ llm_calls: ModelCall[]; journal_entries: PersistedJournalRow[]; offline_runs?: OfflineRun[] }>(
    "diagnostics/traces",
    refreshRev + hostRevision,
    0,
    undefined,
    { staleTime: 20_000 }
  )

  const history = tracesRead?.data?.offline_runs ?? []
  const offline = history.find(row => row.run_id === params.get("offline")) ?? history[0]
  const runs = (evo?.executed_runs ?? []) as DiagnosticRun[]
  const liveCalls = [...((evo?.llm_calls ?? []) as ModelCall[])]
  const pendingCall = evo?.pending_llm_call as ModelCall | undefined
  if (pendingCall && !liveCalls.some((item) => item.call_id === pendingCall.call_id)) liveCalls.push(pendingCall)
  const persistedCalls = ledgerRead?.data?.llm_calls ?? tracesRead?.data?.llm_calls ?? []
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

  const journalRows = ledgerRead?.data?.journal_entries ?? tracesRead?.data?.journal_entries ?? []
  const unknownCount = journalRows.filter((row) => /unknown|pending|timeout|unreconciled/i.test(row.status)).length
  const mcpSafety = ledgerRead?.data?.mcp_safety
  const capGov = ledgerRead?.data?.cap_governance
  const wsMeta = ledgerRead?.data?.workspace || host?.workspace || evo?.workspace
  const auditRows = ledgerRead?.data?.records ?? []
  const capability = host?.capability_check
  const discovered = capability?.discovered

  const defaultTab =
    subPath === "/governance"
      ? "cap"
      : subPath === "/diagnostics"
        ? (runs.length || offline)
          ? "runs"
          : calls.length
            ? "model"
            : "journal"
        : "journal"
  const rawTab = params.has("model") ? "model" : params.has("run") ? "runs" : params.get("tab")
  const validTabs = ["journal", "cap", "manifest", "runs", "model", "ledger", "events"] as const
  const tab =
    rawTab === "governance"
      ? "cap"
      : (validTabs as readonly string[]).includes(rawTab || "")
        ? (rawTab as string)
        : defaultTab

  const runId = params.get("run")
  const modelId = params.get("model")
  const run = runId ? runs.find((item) => String(item.run_index) === runId) : runs.at(-1)
  const model = modelId
    ? calls.find((item) => item.key === modelId || String(item.call_id) === modelId)
    : (filteredCalls.at(-1) ?? calls.at(-1))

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

  if (!evo && evolutionLoading) return <LoadingState label="Loading audit & governance" />

  return (
    <>
      <h1 className="sr-only">Evidence</h1>
      <section className="min-w-0 space-y-2.5">
        <EvidenceRouteStrip evo={evo} unknownCount={unknownCount} />
        {ledgerRead?.error && (
          <p role="alert" className="notice notice-error">
            {ledgerRead.error}
          </p>
        )}
        <Tabs
          value={tab}
          onValueChange={(value) => setParams(value === "model" ? { tab: "model" } : { tab: value })}
        >
          <div className="flex flex-wrap items-center gap-1.5">
            <TabsList className="h-auto flex-wrap">
              <TabsTrigger value="journal" className="text-xs">
                WAL Intent Journal{journalRows.length ? ` (${journalRows.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="cap" className="text-xs">
                CaP Governance
                {capGov?.gate2_summary?.blocked_regression_count
                  ? ` (${capGov.gate2_summary.blocked_regression_count} blocked)`
                  : ""}
              </TabsTrigger>
              <TabsTrigger value="manifest" className="text-xs">
                Ownership &amp; Contract
              </TabsTrigger>
              <TabsTrigger value="runs" className="text-xs">
                Executions{runs.length ? ` (${runs.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="model" className="text-xs">
                LLM Drafts{calls.length ? ` (${calls.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="ledger" className="text-xs">
                Audit Ledger{auditRows.length ? ` (${auditRows.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="events" className="text-xs">
                Events{trainingLogs.length ? ` (${trainingLogs.length})` : ""}
              </TabsTrigger>
            </TabsList>

            <div className="ml-auto flex flex-wrap items-center gap-1.5">
              {host?.evidence_source && <EvidenceBadge source={host.evidence_source} compact />}
              <SimpleTooltip content="Copy correlated JSON debug trace bundle">
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  onClick={() => void copyTraceBundle()}
                >
                  {copiedBundle ? <IconCheck size={12} /> : <IconCopy size={12} />}
                  {copiedBundle ? "Copied" : "Copy trace"}
                </Button>
              </SimpleTooltip>
              <SimpleTooltip content="Refresh ledger">
                <Button
                  size="icon-xs"
                  variant="ghost"
                  aria-label="Refresh ledger"
                  onClick={() => refresh((v) => v + 1)}
                >
                  <IconRefresh size={13} />
                </Button>
              </SimpleTooltip>
            </div>
          </div>

          <TabsContent value="journal" className="mt-2 space-y-3">
            {!ledgerRead && !tracesRead ? (
              <LoadingState label="Loading transactional ledger" />
            ) : (
              <>
                <div className="grid gap-2 text-xs tabular-nums sm:grid-cols-2 lg:grid-cols-4">
                  <HoverCard>
                    <HoverCardTrigger asChild>
                      <div className="cursor-default rounded-lg border bg-card px-3 py-2 transition-colors hover:border-primary/40">
                        <div className="text-2xs text-muted-foreground">Journaled tools</div>
                        <div className="mt-0.5 flex items-center gap-1.5 font-mono text-sm font-semibold text-foreground">
                          <IconLock size={14} className="text-warning" aria-hidden />
                          {mcpSafety ? mcpSafety.journaled_tools.length : "—"}
                        </div>
                      </div>
                    </HoverCardTrigger>
                    <HoverCardContent align="start" className="w-72 space-y-1.5">
                      <div className="text-2xs font-semibold text-foreground">Non-idempotent journaled tools</div>
                      <div className="flex flex-wrap gap-1 font-mono text-2xs">
                        {mcpSafety?.journaled_tools.length ? (
                          mcpSafety.journaled_tools.map((t) => (
                            <span key={t} className="rounded bg-warning/15 px-1.5 py-0.5 text-foreground">
                              {t}
                            </span>
                          ))
                        ) : (
                          <span className="text-muted-foreground">None discovered</span>
                        )}
                      </div>
                    </HoverCardContent>
                  </HoverCard>

                  <SimpleTooltip
                    content={
                      unknownCount > 0
                        ? `${unknownCount} unknown receipt(s) require reconciliation`
                        : "All persisted WAL receipts confirmed"
                    }
                  >
                    <div className="cursor-default rounded-lg border bg-card px-3 py-2">
                      <div className="text-2xs text-muted-foreground">WAL records</div>
                      <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">{journalRows.length}</div>
                    </div>
                  </SimpleTooltip>

                  <HoverCard>
                    <HoverCardTrigger asChild>
                      <div className="cursor-default rounded-lg border bg-card px-3 py-2 transition-colors hover:border-primary/40">
                        <div className="text-2xs text-muted-foreground">MCP contract</div>
                        <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">
                          {mcpSafety ? `${mcpSafety.total_tools} tools` : "—"}
                        </div>
                      </div>
                    </HoverCardTrigger>
                    {mcpSafety && (
                      <HoverCardContent align="center" className="w-76 space-y-1 font-mono text-2xs">
                        <div className="font-sans font-semibold text-foreground">Discovered MCP Contract</div>
                        <div className="break-all text-muted-foreground">sha256: {mcpSafety.tools_sha256}</div>
                        <div className="pt-1 text-foreground">
                          {mcpSafety.journaled_tools.length} journaled · {mcpSafety.actuation_tools.length} actuation ·{" "}
                          {mcpSafety.read_only_tools.length} read-only
                        </div>
                      </HoverCardContent>
                    )}
                  </HoverCard>

                  <SimpleTooltip content="Local WAL alone never implies physical exactly-once; unknown outcomes require host query reconciliation.">
                    <div className="cursor-default rounded-lg border bg-card px-3 py-2">
                      <div className="text-2xs text-muted-foreground">Reconciliation</div>
                      <div className="mt-0.5 flex items-center gap-1 text-sm font-medium text-foreground">
                        <IconShieldCheck size={14} className="text-primary" aria-hidden />
                        Query-first (no blind retry)
                      </div>
                    </div>
                  </SimpleTooltip>
                </div>
                <PersistedJournalTable rows={journalRows} />
              </>
            )}
          </TabsContent>

          <TabsContent value="cap" className="mt-2 space-y-3">
            {!ledgerRead ? (
              <LoadingState label="Loading Two-Phase CaP governance" />
            ) : (
              <>
                <div className="grid gap-2 text-xs tabular-nums sm:grid-cols-2 lg:grid-cols-4">
                  <div className="rounded-lg border bg-card px-3 py-2">
                    <div className="text-2xs text-muted-foreground">Isolated workspace</div>
                    <div className="mt-0.5 truncate font-mono text-sm font-semibold text-foreground">
                      {wsMeta?.workspace_id || "default"}
                    </div>
                    <div className="truncate text-2xs text-muted-foreground">
                      {[wsMeta?.project_group, wsMeta?.sub_board].filter(Boolean).join(" · ") || "default"}
                    </div>
                  </div>

                  <HoverCard>
                    <HoverCardTrigger asChild>
                      <div className="cursor-default rounded-lg border bg-card px-3 py-2 transition-colors hover:border-primary/40">
                        <div className="text-2xs text-muted-foreground">Frozen policy SemVer</div>
                        <div className="mt-0.5 flex items-center gap-1.5 font-mono text-sm font-semibold text-foreground">
                          <IconTag size={14} className="text-primary" aria-hidden />
                          {capGov?.latest_policy_version || "untagged"}
                        </div>
                        <div className="text-2xs text-muted-foreground">
                          next: <span className="font-mono">{capGov?.next_policy_semver || "policy/v0.1.0"}</span>
                        </div>
                      </div>
                    </HoverCardTrigger>
                    <HoverCardContent align="start" className="w-72 space-y-1.5 text-2xs">
                      <div className="font-semibold text-foreground">Policy SemVer Lineage</div>
                      {capGov?.policy_semver_tags?.length ? (
                        <div className="flex flex-wrap gap-1 font-mono">
                          {capGov.policy_semver_tags.map((t) => (
                            <PolicySemverBadge key={t} version={t} />
                          ))}
                        </div>
                      ) : (
                        <div className="text-muted-foreground">No policy/v* tags minted in this workspace yet.</div>
                      )}
                    </HoverCardContent>
                  </HoverCard>

                  <div className="rounded-lg border bg-card px-3 py-2">
                    <div className="text-2xs text-muted-foreground">Gate-2 &amp; sandbox mounts</div>
                    <div className="mt-0.5 flex items-center gap-1.5 font-mono text-sm font-semibold text-foreground">
                      {(capGov?.gate2_summary?.blocked_regression_count ?? 0) > 0 ? (
                        <IconAlertTriangle size={14} className="text-destructive" aria-hidden />
                      ) : (
                        <IconCheck size={14} className="text-primary" aria-hidden />
                      )}
                      {capGov?.gate2_summary?.active_mounted_count ?? 0} mounted
                    </div>
                    <div className="text-2xs text-muted-foreground">
                      {capGov?.gate2_summary?.verified_main_count ?? 0} verified ·{" "}
                      {capGov?.gate2_summary?.blocked_regression_count ?? 0} blocked
                    </div>
                  </div>

                  <div className="rounded-lg border bg-card px-3 py-2">
                    <div className="text-2xs text-muted-foreground">Stage-2 eval receipts</div>
                    <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">
                      {capGov?.benchmark_log_entries?.length ?? 0}
                    </div>
                    <div className="text-2xs text-muted-foreground">0 online code generation</div>
                  </div>
                </div>

                {Boolean(capGov?.gate2_summary?.blocked_skills?.length) && (
                  <div className="rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-xs space-y-1.5">
                    <div className="flex items-center gap-1.5 font-semibold text-destructive">
                      <IconAlertTriangle size={14} aria-hidden />
                      Gate-2 Regression Hold — Blocked from EKB main merge
                    </div>
                    <div className="grid gap-1.5 sm:grid-cols-2">
                      {capGov!.gate2_summary!.blocked_skills.map((item) => (
                        <div key={item.skill_name} className="rounded border border-destructive/25 bg-card px-2.5 py-1.5 font-mono text-2xs">
                          <div className="font-semibold text-foreground">
                            {item.skill_name} ({item.embodiment_id})
                            {item.regression_summary
                              ? ` · ${item.regression_summary.passed}/${item.regression_summary.total} passed`
                              : ""}
                          </div>
                          {item.regressed_tasks.length > 0 && (
                            <div className="text-destructive">
                              regressed_tasks: [{item.regressed_tasks.join(", ")}]
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {Boolean(capGov?.facts_calibration?.length) && (
                  <div className="space-y-1.5">
                    <div className="text-2xs font-semibold tracking-wide text-muted-foreground uppercase">
                      Runtime FACTS.md Calibration
                    </div>
                    <RuntimeCalibrationStrip items={capGov!.facts_calibration} />
                  </div>
                )}

                <div className="space-y-1.5">
                  <div className="text-2xs font-semibold tracking-wide text-muted-foreground uppercase">
                    Stage-2 Frozen Evaluation Log (BENCHMARK_LOG.md)
                  </div>
                  <BenchmarkEvalLogTable entries={capGov?.benchmark_log_entries || []} />
                </div>
              </>
            )}
          </TabsContent>

          <TabsContent value="manifest" className="mt-2 space-y-3">
            {discovered ? (
              <div className="space-y-3 rounded-lg border bg-card p-3 text-xs">
                <dl className="grid gap-x-4 gap-y-2 sm:grid-cols-2 lg:grid-cols-4">
                  {Object.entries({
                    "Plane 1 · Perception owner": discovered.perception_owner,
                    "Plane 2 · Policy governance": "SIRA AST + SQLite WAL + Blackboard",
                    "Plane 3 · Execution authority": discovered.execution_authority,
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
                        <SimpleTooltip key={t.name} content={t.description}>
                          <li
                            className={`inline-flex cursor-default items-center gap-1 rounded px-1.5 py-0.5 font-mono text-2xs ${
                              t.journaled
                                ? "bg-warning/15 text-foreground ring-1 ring-warning/40"
                                : t.read_only
                                  ? "bg-muted text-muted-foreground"
                                  : "bg-secondary text-secondary-foreground"
                            }`}
                          >
                            {t.journaled && <IconLock size={11} aria-hidden />}
                            {t.name}
                          </li>
                        </SimpleTooltip>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            ) : (
              <EmptyState message="No capability contract discovered." />
            )}
            {ledgerRead?.data?.manifest != null && (
              <details className="rounded-lg border bg-card px-3 py-2 text-xs">
                <summary className="cursor-pointer font-medium text-muted-foreground hover:text-foreground">
                  Raw embodiment manifest JSON
                </summary>
                <RecordView value={ledgerRead.data.manifest} className="mt-2 max-h-[calc(100dvh-18rem)]" />
              </details>
            )}
          </TabsContent>

          <TabsContent value="runs" className="mt-2 space-y-2">
            {offline && (
              <section className="space-y-1 rounded border p-3 text-xs" aria-label="Offline acceptance history">
                <h3 className="font-semibold">Offline acceptance history</h3>
                <ItemSwitcher value={offline.run_id} label="Offline run" className="font-mono text-xs"
                  options={history.map(row => ({ value: row.run_id, label: row.run_id }))}
                  onValueChange={value => setParams({ tab: "runs", offline: value })} />
                <p>{offline.task} · Seed {offline.seed} · {offline.passed ? "Episode passed" : "Episode failed"} · {offline.promotion == null ? "Promotion unconfirmed" : offline.promotion ? "Promoted" : "Not promoted"}</p>
                <p>{offline.phase} {offline.workspace_has_stage2_receipts ? "Stage 2 receipts exist in this workspace" : "No Stage 2 receipt in this workspace"}</p>
                <p className="break-all font-mono">{offline.run_id} · SHA-256 {offline.skill_sha256}</p>
                {[["Episode receipt", offline.receipt], ["System diagnosis", offline.diagnosis]].map(([label, name]) => name && (
                  <a key={label} className="mr-3 underline" href={scopedBaseUrl() + "api/diagnostics/receipt?name=" + encodeURIComponent(name)}>{label}</a>
                ))}
              </section>
            )}
            {runs.length > 0 && (
              <ItemSwitcher
                value={run ? String(run.run_index) : ""}
                onValueChange={(value) => setParams({ tab: "runs", run: value })}
                label="Execution snapshot"
                className="h-7 min-w-52 font-mono text-xs"
                options={[...runs].reverse().map((item) => ({
                  value: String(item.run_index),
                  label: `#${item.run_index} · ${item.label || item.stage}`,
                }))}
              />
            )}
            {run ? (
              <>
                <p className="muted wrap-anywhere font-mono">
                  {[run.stage, run.status, run.source_sha256?.slice(0, 12)].filter(Boolean).join(" · ")}
                </p>
                <CopyRecord key={run.run_index} label="Executed Python" text={run.source} lang="python" className="max-h-[calc(100dvh-14rem)]" />
                <details className="text-xs">
                  <summary className="text-muted-foreground">Tool calls ({run.methods?.length ?? 0})</summary>
                  <RecordView value={run.methods ?? []} className="mt-1 max-h-56" />
                </details>
                <IntentJournal entries={run.journal_entries} />
              </>
            ) : (
              <EmptyState message="No execution recorded in this live session." />
            )}
          </TabsContent>

          <TabsContent value="model" className="mt-2 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filter model calls">
                {[
                  { id: "all", label: `All (${calls.length})` },
                  ...(liveCalls.length ? [{ id: "live", label: `Live (${liveCalls.length})` }] : []),
                  ...(errorCallsCount ? [{ id: "errors", label: `Errors (${errorCallsCount})` }] : []),
                  ...origins.slice(0, 4).map((origin) => ({ id: origin, label: origin })),
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={modelFilter === opt.id}
                    onClick={() => setModelFilter(opt.id)}
                    className={`rounded px-1.5 py-0.5 font-mono text-2xs transition-colors ${
                      modelFilter === opt.id
                        ? "bg-primary font-medium text-primary-foreground"
                        : "bg-muted text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <span className="rounded border border-warning/40 bg-warning/15 px-1.5 py-0.5 font-mono text-2xs font-medium text-foreground">
                Draft — Not Hardware Approval
              </span>
            </div>
            {filteredCalls.length > 0 && (
              <ItemSwitcher
                value={model ? model.key : ""}
                onValueChange={(value) => setParams({ tab: "model", model: value })}
                label="Model exchange"
                className="h-7 min-w-56 font-mono text-xs"
                options={[...filteredCalls].reverse().map((item) => ({
                  value: item.key,
                  label: [
                    item.persisted ? (item.recorded_utc?.slice(0, 19).replace("T", " ") || "trace") : "live",
                    `#${item.call_id}`,
                    item.origin,
                    item.status,
                  ]
                    .filter(Boolean)
                    .join(" · "),
                }))}
              />
            )}
            {model ? (
              <>
                <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-muted-foreground">
                  <span className="tag">{model.persisted ? "persisted trace" : "live session"}</span>
                  <span>
                    {[
                      model.provider && agentLabel(model.provider),
                      model.model,
                      model.reasoning_effort,
                      typeof model.wall_s === "number" ? `${model.wall_s.toFixed(1)}s` : null,
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                  </span>
                </div>
                <div className="grid gap-2 lg:grid-cols-2">
                  <CopyRecord key={`prompt-${model.key}`} label="Prompt" text={model.prompt} className="max-h-[calc(100dvh-15rem)]" />
                  <CopyRecord key={`response-${model.key}`} label="Response (Draft)" text={model.raw_response} lang="fenced" className="max-h-[calc(100dvh-15rem)]" />
                </div>
              </>
            ) : (
              <EmptyState message="No model exchange recorded." />
            )}
          </TabsContent>

          <TabsContent value="ledger" className="mt-2">
            {auditRows.length ? (
              <div className="overflow-x-auto rounded-lg border bg-card">
                <table className="w-full text-left text-xs tabular-nums">
                  <thead className="bg-muted/70 text-muted-foreground">
                    <tr>
                      {["UTC", "Git SHA", "Suite", "Accuracy", "p95 (ms)", "Safety (dup/unk)", "Decision"].map((label) => (
                        <th key={label} scope="col" className="px-2.5 py-1.5 font-medium">
                          {label}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {[...auditRows].reverse().map((row, index) => (
                      <tr key={index} className="border-t align-top">
                        <td className="px-2.5 py-1.5 font-mono">{row.recorded_utc || "—"}</td>
                        <td className="px-2.5 py-1.5"><code>{row.git_sha?.slice(0, 10) || "—"}</code></td>
                        <td className="px-2.5 py-1.5">
                          <div>{row.suite || "—"}</div>
                          {row.evidence_source && <EvidenceBadge source={row.evidence_source} compact className="mt-0.5" />}
                        </td>
                        <td className="px-2.5 py-1.5 font-mono">
                          {row.passed != null && row.total != null ? `${row.passed}/${row.total}` : "—"}
                        </td>
                        <td className="px-2.5 py-1.5 font-mono">{row.p95_ms?.toFixed(1) ?? "—"}</td>
                        <td className="px-2.5 py-1.5 font-mono">
                          {row.duplicate_non_idempotent ?? 0} / {row.unreconciled_unknown ?? 0}
                        </td>
                        <td className="px-2.5 py-1.5">
                          <span className="tag">{row.decision?.reason_code || "—"}</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <EmptyState message="No audit records." />
            )}
          </TabsContent>

          <TabsContent value="events" className="mt-2">
            <EventLogView events={trainingLogs} searchable />
          </TabsContent>
        </Tabs>
      </section>
    </>
  )
}
