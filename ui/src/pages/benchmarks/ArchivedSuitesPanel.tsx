import { useState } from "react"
import { useNavigate } from "react-router"
import { IconPlayerPlay } from "@tabler/icons-react"
import { EmptyState } from "../../components/empty-state"
import { ItemSwitcher } from "../../components/item-switcher"
import { LoadingState } from "../../components/loading-state"
import { Button } from "../../components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../../components/ui/tabs"
import { base, useRead } from "../../lib/api"
import { useWorkspace } from "../../workspace"
import { RecordView } from "../audit/RecordHelpers"

export interface TaskScore {
  passed?: number | null
  total?: number | null
  pass_rate?: number | null
  has_policy?: boolean
}

export interface Suite {
  label: string
  tasks: { task_key: string; language: string; scores: Record<string, TaskScore> }[]
  methods: string[]
  method_labels: Record<string, string>
  default_left: string
  default_right: string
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

interface Comparison {
  evidence_source: string
  task_language: string
  unified_diff?: string
  left: ArchivedPolicy
  right: ArchivedPolicy
}

export interface CoverageRow {
  family: string
  platform: string
  domain: string
  evidence_source: string
  rax_scope: string
  sira_status?: string
  sira_result?: string
  action_type: string
  action_target: string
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

function scoreLabel(score?: TaskScore) {
  return score?.passed != null && score.total != null ? `${score.passed}/${score.total}` : "—"
}

function scoreRate(score?: TaskScore): number | null {
  if (!score) return null
  if (typeof score.pass_rate === "number") return score.pass_rate
  if (typeof score.passed === "number" && typeof score.total === "number" && score.total > 0) {
    return score.passed / score.total
  }
  return null
}

export function pickDefaultTask(suite?: Suite, left?: string, right?: string) {
  if (!suite?.tasks.length) return ""
  let best = suite.tasks[0].task_key
  let bestDelta = -Infinity
  for (const task of suite.tasks) {
    const l = left ? scoreRate(task.scores?.[left]) : null
    const r = right ? scoreRate(task.scores?.[right]) : null
    if (l !== null && r !== null && l - r > bestDelta) {
      bestDelta = l - r
      best = task.task_key
    }
  }
  return best
}

function isSiraMethod(id: string, row: ArchiveMethod) {
  const normalized = `${id} ${(row.label || "").replace(/\bCRAFT\b/gi, "SIRA")}`.toLowerCase()
  return id === "craft_full" || normalized.includes("sira")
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

export function BenchmarkComparator({ catalog, initialSuite = "" }: { catalog: Record<string, Suite>; initialSuite?: string }) {
  const { command, pending } = useWorkspace()
  const navigate = useNavigate()
  const defaultSuiteKey =
    (initialSuite && catalog[initialSuite] ? initialSuite : "") ||
    (catalog.libero_spatial ? "libero_spatial" : Object.keys(catalog)[0] || "")
  const [query, setQuery] = useState({ suite: defaultSuiteKey, task: "", left: "", right: "" })
  const activeSuiteKey = query.suite && catalog[query.suite] ? query.suite : defaultSuiteKey
  const suite = catalog[activeSuiteKey]
  const resolvedLeft =
    query.left || (suite?.methods.includes(suite.default_left) ? suite.default_left : suite?.methods[0]) || ""
  const resolvedRight =
    query.right || (suite?.methods.includes(suite.default_right) ? suite.default_right : suite?.methods[1] ?? suite?.methods[0]) || ""
  const resolvedTask = query.task || pickDefaultTask(suite, resolvedLeft, resolvedRight)
  const selection = { suite: activeSuiteKey, task: resolvedTask, left: resolvedLeft, right: resolvedRight }
  const ready = Boolean(suite && selection.task && selection.left && selection.right)
  const result = useRead<Comparison>(ready ? "compare/policy?" + new URLSearchParams(selection) : null, 0, 0, undefined, {
    staleTime: 300_000,
    keepPrevious: true,
  })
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
            label={label}
            className="h-7 w-full min-w-0 text-xs"
            placeholder={label}
            options={(values ?? []).map(([value, lbl]) => ({ value, label: lbl }))}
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
                  <th scope="col" className="px-2 py-1 text-left font-medium">Task</th>
                  {suite.methods.map((method) => (
                    <th key={method} scope="col" className="px-2 py-1 font-medium">{suite.method_labels[method] || method}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {suite.tasks.map((task) => (
                  <tr key={task.task_key} className={`border-t ${selection.task === task.task_key ? "bg-accent/40" : ""}`}>
                    <th scope="row" className="px-2 py-1 text-left font-mono" title={task.language}>{task.task_key}</th>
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
              <TabsTrigger value="compare" className="text-xs">Sources</TabsTrigger>
              <TabsTrigger value="diff" className="text-xs">Diff</TabsTrigger>
            </TabsList>
            <span className="muted truncate">{result.data.task_language} · {result.data.evidence_source}</span>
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
              </div>
            )}
          </div>
          <TabsContent value="compare" className="mt-2 grid gap-2 lg:grid-cols-2">
            {[result.data.left, result.data.right].map((policy, index) => (
              <section key={index} className="min-w-0 space-y-1">
                <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
                  <strong className="font-medium">{policy.label} · {scoreLabel(policy.task_score)}</strong>
                  {policy.file && (
                    <span className="muted font-mono">
                      {policy.lines}L{policy.source_sha256 ? ` · ${policy.source_sha256.slice(0, 10)}` : ""}
                    </span>
                  )}
                </div>
                <RecordView value={policy.source || "Policy unavailable."} lang={policy.source ? "python" : "plain"} className="max-h-[calc(100dvh-15rem)]" />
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

export function CoverageTable({
  rows,
  active,
  onSelect,
}: {
  rows: CoverageRow[]
  active: string
  onSelect: (row: CoverageRow) => void
}) {
  const [domain, setDomain] = useState("all")
  const visible = rows.filter((row) => domain === "all" || row.domain === domain)
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-1" role="group" aria-label="Coverage filter">
        {[
          { id: "all", label: "All" },
          { id: "simulation", label: "Simulation" },
          { id: "physical", label: "Physical" },
        ].map((f) => (
          <Button key={f.id} variant={domain === f.id ? "secondary" : "ghost"} size="xs" aria-pressed={domain === f.id} onClick={() => setDomain(f.id)}>
            {f.label}
          </Button>
        ))}
      </div>
      {visible.length ? (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[40rem] text-left text-xs">
            <thead className="bg-muted/70 text-muted-foreground">
              <tr>
                {["Platform", "Evidence", "Scope", "Status", "Action"].map((label) => (
                  <th scope="col" key={label} className="px-2.5 py-1.5 font-medium">{label}</th>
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
                  <td className="px-2.5 py-2 font-mono text-xs">{row.domain} / {row.evidence_source}</td>
                  <td className="px-2.5 py-2">{row.rax_scope}</td>
                  <td className="px-2.5 py-2">
                    <span className="tag">{row.sira_status || "recorded"}</span>
                    <p className="muted mt-0.5">{row.sira_result || "—"}</p>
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
        <EmptyState message="No matching records." />
      )}
    </div>
  )
}

export function ArchiveSummaries() {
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
      {suites.map(([key, suite]) => (
        <details key={key} className="rounded-lg border bg-card px-3 py-2" open>
          <summary className="flex cursor-pointer flex-wrap items-center gap-2 text-xs font-semibold">
            <span>{suite.label}</span>
            {suite.evidence_source && <span className="tag font-normal">{suite.evidence_source}</span>}
            <div className="ml-auto flex items-center gap-2 font-normal" onClick={(e) => e.stopPropagation()}>
              {LIVE_LEADERBOARD_SUITES[key] && (
                <Button size="xs" variant="outline" className="h-6 px-2 text-2xs" disabled={pending} onClick={() => void launchLiveSuite(key, "skills")}>
                  <IconPlayerPlay size={11} />
                  Open &amp; Run Live
                </Button>
              )}
              {suite.report_available && (
                <a href={base + `archive-reports/${key}.html`} target="_blank" rel="noopener noreferrer" className="text-primary hover:underline">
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
                    <th scope="col" className="px-2 py-1 font-medium" key={label}>{label}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {Object.entries(suite.summary_by_method).map(([id, row]) => {
                  const ours = isSiraMethod(id, row)
                  const displayLabel = (row.label || id).replace(/\bCRAFT\b/g, "SIRA")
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
                        {displayLabel}
                      </th>
                      <td className={`px-2 py-1.5 font-mono ${ours ? "font-semibold text-foreground" : ""}`}>
                        {scoreLabel({ ...row, total: row.total ?? row.total_trials })}
                        {row.pass_rate != null && ` (${(row.pass_rate * 100).toFixed(1)}%)`}
                      </td>
                      <td className="px-2 py-1.5 font-mono">{row.dev_llm_calls ?? "—"} / {row.dev_sim_resets ?? "—"}</td>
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
