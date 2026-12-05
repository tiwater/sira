import { Exploration } from "./components/exploration"
import { LiveRunMonitor } from "./components/live-run-monitor"
import { ProviderLogo } from "./components/provider-logo"
import { ScenarioSwitcher } from "./components/scenario-switcher"
import { EmptyState } from "./components/empty-state"
import { LoadingState } from "./components/loading-state"
import { IntentJournal } from "./components/intent-journal"
import { CodeView } from "./components/code-view"
import { EventLogView } from "./components/event-log-view"
import { EvidenceBadge } from "./components/evidence-badge"
import { PerformanceConvergence } from "./components/iteration-timeline"
import { Link, Navigate, useLocation, useSearchParams } from "react-router"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs"
import { useEffect, useId, useRef, useState } from "react"
import {
  IconAdjustmentsHorizontal,
  IconCheck,
  IconCopy,
  IconAlertTriangle,
  IconLock,
  IconPlayerPlay,
  IconPlayerSkipForward,
  IconPlayerStop,
  IconRotate,
  IconSparkles,
} from "@tabler/icons-react"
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
import { Button } from "./components/ui/button"
import { Textarea } from "./components/ui/textarea"
import { ItemSwitcher } from "./components/item-switcher"
import {
  agentLabel,
  invalidateReadCache,
  executionReservesHost,
  modelLabel,
  request,
  useRead,
  type ExecutionHitlState,
  type HitlCorrectionRecord,
  type ModelCatalog,
  type Evolution,
  type SkillPromotion,
} from "./lib/api"
import { useWorkspace } from "./workspace"

function ResetScenario({ hostReserved }: { hostReserved: boolean }) {
  const { pending, command, host, evo } = useWorkspace()
  const source = host?.evidence_source
  if (source !== "simulator" && source !== "fixture") return null
  const disabled = hostReserved || pending || !evo || evo.busy || host?.run_state?.running
  return (
    <AlertDialog>
      <AlertDialogTrigger asChild>
        <Button size="xs" variant="outline" disabled={disabled} title={`Reset ${source}`}>
          <IconRotate size={13} />
          Reset
        </Button>
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Reset scenario?</AlertDialogTitle>
          <AlertDialogDescription>
            Restore default state on the {source} host.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction disabled={disabled} onClick={() => command("reset", { preset: "default" })}>
            Reset
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}

function ScenarioInstruction({ text }: { text: string }) {
  const id = useId()
  const paragraph = useRef<HTMLParagraphElement>(null)
  const [expanded, setExpanded] = useState(false)
  const [long, setLong] = useState(false)
  useEffect(() => {
    const element = paragraph.current
    if (!element) return
    const measure = () => setLong(element.offsetHeight > parseFloat(getComputedStyle(element).lineHeight) * 2 + 1)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return <div className="text-xs leading-relaxed">
    <div id={id} className={expanded ? undefined : "max-h-[2lh] overflow-hidden"}>
      <p ref={paragraph} className="whitespace-pre-wrap wrap-anywhere text-muted-foreground">{text}</p>
    </div>
    {long && <button type="button" aria-controls={id} aria-expanded={expanded}
      className="mt-1 rounded-sm font-medium text-foreground hover:underline focus-visible:outline-ring"
      onClick={() => setExpanded(value => !value)}>
      {expanded ? "Show less" : "Show full instruction"}
    </button>}
  </div>
}

function TrainToolbar({ evo, hostReserved }: { evo: Evolution; hostReserved: boolean }) {
  const { pending, canStop, command, scenario, runProfile, setRunProfile } = useWorkspace()
  const [params, setParams] = useSearchParams()
  const { task, instruction, rounds, active } = scenario
  const catalog = useRead<ModelCatalog>("settings/models", 0, 0, undefined, { staleTime: 30_000 })
  const models = (catalog?.data?.providers ?? []).flatMap(agent =>
    agent.models.filter(model => model.enabled || (active && model.profiles.some(p => p.id === evo.model_profile)))
      .map(model => ({...model, provider: agent.provider, providerName: agentLabel(agent.provider, agent.label)})))
  const profiles = models.flatMap(model => model.profiles)
  const profile = active ? profiles.find(p => p.id === evo.model_profile)
    : profiles.find(p => p.id === runProfile) ?? profiles.find(p => p.id === catalog?.data?.preferred)
      ?? profiles.find(p => p.reasoning_effort === "medium") ?? profiles[0]
  const model = models.find(item => item.profiles.some(p => p.id === profile?.id))
  const setup = {
    ...(!active && profile ? {model_profile: profile.id} : {}),
    task_id: task, task_instruction: instruction, explore_rounds: rounds,
    ...(!active && scenario.selected ? { scenario_id: scenario.selected.id, scenario_revision: scenario.selected.revision } : {}),
  }

  const pinned = params.has("revision") || params.has("probe")
  return (
    <section className="shrink-0 space-y-1.5" aria-label="Scenario controls and run status">
      <header className="mb-3 flex items-center justify-between gap-3">
        <h1 className="text-xl font-semibold tracking-tight">Policy training</h1>
        <a href="#live-context" className="text-xs underline min-[960px]:hidden">View scene</a>
      </header>
      <div className="flex flex-wrap items-center gap-1.5">
        {!active && !evo.scenarios?.length ? (
          <Link to="/settings/scenario" className="flex-1 text-sm underline">Add a scenario in Settings</Link>
        ) : (
          <ScenarioSwitcher scenarios={evo.scenarios ?? []} selected={scenario.selected?.id}
            label={((active ? evo.task_profiles[task] ?? task : scenario.selected?.name) || "Choose scenario").replaceAll("->", "→")}
            disabled={active || pending} onChange={(nextId) => {
              scenario.selectTask(nextId)
              const nextSc = (evo.scenarios ?? []).find((s) => s.id === nextId)
              if (nextSc?.readonly_leaderboard && !hostReserved && !active) {
                void command("execution/reset_task", { task_id: nextSc.task_id, seed: nextSc.default_seed ?? 0 })
              }
            }} />
        )}
        <div className="flex flex-wrap items-center gap-1">
          {!active && (
            <Button
              size="xs"
              disabled={hostReserved || pending || !instruction.trim() || (!active && !profile)}
              onClick={() => command("run/loop", { ...setup, max_iters: 3, fresh: true })}
            >
              <IconPlayerPlay size={13} />
              Run
            </Button>
          )}
          {evo.next_step && (
            <Button
              size="xs"
              variant={active ? "default" : "outline"}
              disabled={hostReserved || pending || !instruction.trim() || (!active && !profile)}
              onClick={() => command("run/step", { ...setup, step: evo.next_step })}
            >
              <IconPlayerSkipForward size={13} />
              {evo.next_step}
            </Button>
          )}
          {evo.busy && (
            <Button
              size="xs"
              variant="destructive"
              disabled={!canStop || evo.stop_requested}
              onClick={() => command("evolve/abort", { reason: "Operator requested stop" })}
            >
              <IconPlayerStop size={13} />
              Stop
            </Button>
          )}
          {active && !evo.busy && (
            <AlertDialog>
              <AlertDialogTrigger asChild>
                <Button size="xs" variant="outline" disabled={pending}>
                  New run
                </Button>
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogHeader>
                  <AlertDialogTitle>Start a new run?</AlertDialogTitle>
                  <AlertDialogDescription>
                    Clears current run state and unlocks scenario selection.
                  </AlertDialogDescription>
                </AlertDialogHeader>
                <AlertDialogFooter>
                  <AlertDialogCancel>Cancel</AlertDialogCancel>
                  <AlertDialogAction
                    onClick={() => {
                      void command("evolve/reset", {})
                    }}
                  >
                    New run
                  </AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
          )}
          <ResetScenario hostReserved={hostReserved} />
          <Button asChild size="icon-xs" variant="ghost">
            <Link to="/settings/scenario" aria-label="Scenario configuration" title="Scenario configuration">
              <IconAdjustmentsHorizontal size={15} />
            </Link>
          </Button>

        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {model && profile ? <>
          <ItemSwitcher fitContent label="Run model" className="h-7 max-w-full" disabled={active || pending}
            options={models.map(m => ({value: m.key, label: modelLabel(m.provider, m.label), description: m.providerName, icon: <ProviderLogo provider={m.provider} />}))} value={model.key}
            onValueChange={key => {
              const choices = models.find(m => m.key === key)!.profiles
              setRunProfile((choices.find(p => p.reasoning_effort === profile.reasoning_effort)
                ?? choices.find(p => p.reasoning_effort === "medium") ?? choices[0]).id)
            }} />
          {profile.reasoning_effort !== "default" && <ItemSwitcher label="Reasoning effort" className="h-7"
            disabled={active || pending || model.profiles.length < 2} value={profile.id}
            options={model.profiles.map(p => ({value: p.id, label: p.reasoning_effort}))} onValueChange={setRunProfile} />}
        </> : active && evo.model_profile ? <span className="muted">{evo.model_profile.split("/").map((part, i) => i === 0 ? agentLabel(part) : part).join(" · ")}</span>
          : !catalog ? <LoadingState label="Checking models" />
          : <Link className="text-xs underline" to="/settings/models">{catalog.error || "Enable models in Settings"}</Link>}
        {pinned && (
          <Button
            size="xs"
            variant="outline"
            className="ml-auto h-6 px-2 text-2xs"
            onClick={() =>
              setParams((current) => {
                current.delete("revision")
                current.delete("probe")
                current.delete("evidence")
                return current
              })
            }
          >
            Follow latest
          </Button>
        )}
      </div>

      {instruction.trim() && (
        <ScenarioInstruction key={instruction} text={instruction} />
      )}

      {hostReserved && <p className="text-sm">Execution is using this host. <Link to="/execution" className="font-medium underline">View the job</Link></p>}
      {evo.busy ? <p role="status" className="text-sm">{evo.busy_detail || evo.phase}</p>
        : !hostReserved && !evo.iterations.length && <p className="text-sm">{active
          ? "No revision yet. Continue the run to generate a policy."
          : "Choose a scenario and model, then run to generate a policy revision."}</p>}
    </section>
  )
}

function PolicyEditor({ source, taskId, disabled, hostReserved }: { source: string; taskId: string; disabled: boolean; hostReserved: boolean }) {
  const { command, host } = useWorkspace()
  const policyId = useId()
  const [draft, setDraft] = useState<string>()
  const [editing, setEditing] = useState(false)
  const policy = draft ?? source
  const dirty = draft !== undefined && draft !== source
  return (
    <div className="work-stack gap-1.5">
      {editing ? (
        <>
          <label htmlFor={policyId} className="sr-only">
            Python policy
          </label>
          <Textarea
            id={policyId}
            value={policy}
            onChange={(event) => setDraft(event.target.value)}
            disabled={disabled}
            className="work-editor min-h-48 border-0 bg-muted font-mono text-xs leading-relaxed"
            spellCheck={false}
            autoCapitalize="off"
            autoCorrect="off"
          />
        </>
      ) : (
        <CodeView code={policy} lang="python" className="max-h-[28rem]" />
      )}
      <div className="flex flex-wrap gap-1.5">
        <AlertDialog>
          <AlertDialogTrigger asChild>
            <Button size="xs" disabled={disabled || hostReserved || !policy.trim()}>
              Execute policy
            </Button>
          </AlertDialogTrigger>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle className="flex flex-wrap items-center gap-2">
                <span>Execute policy?</span>
                <EvidenceBadge source={host?.evidence_source} />
              </AlertDialogTitle>
              <AlertDialogDescription>
                Runs AST check and dispatches to the active host ({host?.evidence_source || "unavailable"}).
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Cancel</AlertDialogCancel>
              <AlertDialogAction disabled={disabled || hostReserved} onClick={() => command("evolve/execute", { task_id: taskId, source: policy })}>
                Execute
              </AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
        <Button size="xs" variant="outline" disabled={disabled} onClick={() => setEditing((v) => !v)}>
          {editing ? "Highlight view" : "Edit Python"}
        </Button>
        {dirty && (
          <Button size="xs" variant="outline" disabled={disabled} onClick={() => setDraft(undefined)}>
            Discard
          </Button>
        )}
      </div>
    </div>
  )
}

function PromotionEvidence({ promotion, evo }: { promotion?: SkillPromotion | null; evo: Evolution }) {
  if (!promotion) return null
  const skill = promotion.skill_path && evo.available_skills.find((item) => item.skill_md_path === promotion.skill_path)
  return (
    <div className="flex flex-wrap items-center gap-2 py-1.5 text-xs">
      <span className="tag">{promotion.stage?.replaceAll("_", " ") || "Promoted"}</span>
      {promotion.tag && <code className="break-all text-xs">{promotion.tag}</code>}
      {promotion.commit && <span className="muted font-mono">{promotion.commit}</span>}
      {skill && (
        <Button asChild size="xs" variant="outline" className="ml-auto">
          <Link to={"/skills/" + encodeURIComponent(skill.skill_py_path)}>Open {skill.skill_name}</Link>
        </Button>
      )}
    </div>
  )
}

function HardeningResults({ evo }: { evo: Evolution }) {
  const summary = evo.step_value_summary
  const verification = summary.last_multiseed
  const refinement = evo.iterations.filter((item) => item.origin === "speed_optimize" && item.pareto_decision).at(-1)
  const decision = refinement?.pareto_decision
  const [params, setParams] = useSearchParams()
  if (!verification && summary.first_pass_wall_s == null && summary.optimized_iter == null && !(refinement && decision)) {
    return null
  }
  return (
    <div className="border-t py-2 text-xs space-y-1.5 tabular-nums">
      {verification && (
        <div className="space-y-1.5">
          <p className="font-medium">
            {verification.source_sha256 ? `Rev ${verification.iter_index} · ${verification.source_sha256.slice(0, 10)}` : "Historical check · revision not recorded"} · {verification.passed_seeds.length}/{verification.seeds.length} seeds passed · {verification.task_id} · p50{" "}
            {verification.p50_s}s · p95 {verification.p95_s}s
          </p>
          <PromotionEvidence promotion={verification.promotion} evo={evo} />
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="text-muted-foreground">
                  {["Seed", "Verdict", "Time", "Calls", "Detail"].map((label) => (
                    <th scope="col" key={label} className="px-1.5 py-1 font-medium">
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {verification.results.map((row) => (
                  <tr key={row.seed} className="border-t">
                    <th scope="row" className="px-1.5 py-1 font-mono">
                      {row.seed}
                    </th>
                    <td className="px-1.5 py-1">{row.passed ? "Pass" : "Fail"}</td>
                    <td className="px-1.5 py-1 font-mono">{row.wall_s}s</td>
                    <td className="px-1.5 py-1 font-mono">{row.calls}</td>
                    <td className="px-1.5 py-1 text-muted-foreground">{row.detail || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      {(summary.first_pass_wall_s != null || summary.optimized_iter != null) && (
        <p className="muted font-mono">
          {summary.first_pass_wall_s != null &&
            `First pass: rev ${summary.first_pass_iter} (${summary.first_pass_wall_s}s, ${summary.first_pass_calls} calls)`}
          {summary.first_pass_wall_s != null && summary.optimized_iter != null && " · "}
          {summary.optimized_iter != null &&
            `Optimized: ${summary.optimized_wall_s}s${
              summary.optimized_speedup_pct != null
                ? ` (${Math.abs(summary.optimized_speedup_pct)}% ${summary.optimized_speedup_pct >= 0 ? "faster" : "slower"})`
                : ""
            }`}
        </p>
      )}
      {refinement && decision && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium">Speed refinement: {decision.accepted ? "Accepted" : "Declined"}</span>
          <span className="muted">{decision.detail || decision.reason_code || ""}</span>
          <Button
            size="xs"
            variant="outline"
            className="ml-auto"
            aria-pressed={params.get("revision") === String(refinement.iter_index)}
            onClick={() => setParams({ revision: String(refinement.iter_index) })}
          >
            Rev {refinement.iter_index}
          </Button>
        </div>
      )}
    </div>
  )
}

function StructuredVerification({
  selected,
  evo,
}: {
  selected: Evolution["iterations"][number]
  evo: Evolution
}) {
  const ast = selected.ast_check
  const exec = selected.execution
  const verify = exec?.verify_result
  const metrics = verify?.metrics && typeof verify.metrics === "object" ? Object.entries(verify.metrics) : []
  const profile = exec?.profile
  const topTools = profile?.by_tool?.slice(0, 5) ?? []
  const totalMcpMs = profile?.total_mcp_ms ?? 0
  const refusals = exec?.limit_refusals ?? []
  const attr = selected.attribution
  const journalCount = selected.journal_entries?.length ?? 0

  return (
    <div className="space-y-2.5 text-xs">
      <PromotionEvidence promotion={selected.promotion} evo={evo} />

      <div className="grid gap-2 sm:grid-cols-3 tabular-nums">
        <div className="rounded-lg border bg-card px-2.5 py-2">
          <div className="text-2xs text-muted-foreground">AST sandbox gate</div>
          <div className="mt-0.5 flex items-center gap-1 font-medium text-foreground">
            {ast?.compliant === false ? (
              <IconAlertTriangle size={13} className="text-destructive" aria-hidden />
            ) : (
              <IconCheck size={13} className="text-primary" aria-hidden />
            )}
            {ast ? (ast.compliant ? "Compliant" : "Blocked") : "Not checked"}
          </div>
          {Boolean(ast?.violations?.length) && (
            <p className="mt-0.5 text-2xs text-destructive">{ast?.violations?.join("; ")}</p>
          )}
        </div>

        <div className="rounded-lg border bg-card px-2.5 py-2">
          <div className="text-2xs text-muted-foreground">Independent verifier</div>
          <div className="mt-0.5 font-medium text-foreground">
            {verdict(verify?.passed, verify?.status)}
          </div>
          {verify?.detail && <p className="mt-0.5 line-clamp-2 text-2xs text-muted-foreground">{verify.detail}</p>}
        </div>

        <div className="rounded-lg border bg-card px-2.5 py-2">
          <div className="text-2xs text-muted-foreground">4-layer attribution</div>
          <div className="mt-0.5 font-mono font-medium text-foreground">
            {attr?.layer ? `${attr.layer}${attr.code ? ` · ${attr.code}` : ""}` : "None"}
          </div>
          {attr?.summary && <p className="mt-0.5 line-clamp-2 text-2xs text-muted-foreground">{attr.summary}</p>}
        </div>
      </div>

      {metrics.length > 0 && (
        <div className="flex flex-wrap gap-1.5 rounded-lg border bg-card px-2.5 py-2 font-mono text-2xs tabular-nums">
          {metrics.map(([key, val]) => (
            <span key={key} className="tag font-mono">
              <span className="text-muted-foreground">{key.replaceAll("_", " ")}:</span>{" "}
              <strong className="font-medium text-foreground">{typeof val === "number" ? String(val) : String(val)}</strong>
            </span>
          ))}
        </div>
      )}

      {(topTools.length > 0 || refusals.length > 0) && (
        <div className="space-y-2 rounded-lg border bg-card px-2.5 py-2 text-xs tabular-nums">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium text-foreground">MCP execution profile</span>
            <span className="font-mono text-2xs text-muted-foreground">
              {profile?.total_calls ?? exec?.methods?.length ?? 0} calls · {totalMcpMs.toFixed(0)} ms
              {typeof profile?.p95_call_ms === "number" ? ` · p95 ${profile.p95_call_ms.toFixed(0)} ms` : ""}
              {refusals.length > 0 ? ` · ${refusals.length} limit refusal(s)` : ""}
            </span>
          </div>
          {topTools.length > 0 && (
            <div className="space-y-1">
              {topTools.map((row) => {
                const share = totalMcpMs > 0 ? Math.min(100, Math.round((row.total_ms / totalMcpMs) * 100)) : 0
                const isBottleneck = profile?.bottleneck_tool === row.tool && share >= 45
                return (
                  <div key={row.tool} className="space-y-0.5">
                    <div className="flex items-center justify-between gap-2 font-mono text-2xs">
                      <span className={isBottleneck ? "font-medium text-warning" : "text-foreground"}>
                        {row.tool}
                      </span>
                      <span className="text-muted-foreground">
                        {row.calls}× · {row.total_ms.toFixed(0)} ms ({share}%)
                      </span>
                    </div>
                    <div className="h-1 w-full overflow-hidden rounded-full bg-secondary">
                      <div
                        className={`h-full rounded-full ${isBottleneck ? "bg-warning" : "bg-primary"}`}
                        style={{ width: `${Math.max(4, share)}%` }}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          )}
          {Boolean(profile?.optimization_hints?.length) && (
            <ul className="list-disc space-y-0.5 pl-4 text-2xs text-muted-foreground">
              {profile!.optimization_hints!.map((hint, idx) => (
                <li key={idx}>{hint}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {exec && (
        <div className="space-y-1.5">
          {journalCount > 0 && (
            <div className="flex items-center gap-1.5 text-2xs font-medium text-foreground">
              <IconLock size={12} className="text-warning" aria-hidden />
              <span>{journalCount} journaled non-idempotent command(s)</span>
            </div>
          )}
          <IntentJournal entries={selected.journal_entries} />
        </div>
      )}

      <details className="rounded-lg border bg-card px-2.5 py-1.5">
        <summary className="cursor-pointer text-2xs text-muted-foreground hover:text-foreground">
          Raw verification &amp; method trace JSON ({exec?.methods?.length ?? 0} calls)
        </summary>
        <CodeView
          lang="json"
          className="mt-1.5 max-h-72"
          code={JSON.stringify(
            {
              syntax: selected.ast_check,
              verifier: exec?.verify_result,
              attribution: selected.attribution,
              profile: exec?.profile,
              limit_refusals: exec?.limit_refusals,
              methods: exec?.methods,
            },
            null,
            2
          )}
        />
      </details>
    </div>
  )
}

function verdict(passed?: boolean, status?: string) {
  if (status === "unverified" || passed == null) return "Unverified"
  return passed ? "Passed" : "Failed"
}

function RevisionEvidence({ evo, hostReserved }: { evo: Evolution; hostReserved: boolean }) {
  const { pending, command, trainingLogs } = useWorkspace()
  const [params, setParams] = useSearchParams()
  const [copiedTrace, setCopiedTrace] = useState(false)
  const selected =
    evo.iterations.find((item) => String(item.iter_index) === params.get("revision")) ??
    evo.iterations[evo.active_iter_index] ??
    evo.iterations.at(-1)
  const { hash } = useLocation()
  const section = useRef<HTMLDivElement>(null)
  const hasRevision = Boolean(selected)
  useEffect(() => {
    if (hash === "#policy-revisions" && hasRevision) {
      section.current?.scrollIntoView({ block: "start" })
      section.current?.focus({ preventScroll: true })
    }
  }, [hash, hasRevision])
  if (!selected) return null
  const baseline = selected.revision_baseline
  const baselineRevision =
    baseline &&
    evo.iterations.find((item) => item.iter_index === baseline.iter_index && item.source_sha256 === baseline.source_sha256)
  const active = evo.iterations[evo.active_iter_index]?.iter_index === selected.iter_index
  const disabled = pending || evo.busy
  const attr = selected.attribution as { layer?: string; code?: string } | undefined
  const matchedCallId =
    selected.llm_meta?.call_id ??
    evo.llm_calls?.find((c) => c.iter_index === selected.iter_index)?.call_id
  const matchedRun = evo.executed_runs
    ?.filter((r) => r.iter_index === selected.iter_index && (!r.source_sha256 || r.source_sha256 === selected.source_sha256))
    .at(-1)

  const execution = selected.execution
  const gate = [selected.seed_verification, evo.step_value_summary.last_multiseed].find(report =>
    report && report.task_id === evo.task_id && report.iter_index === selected.iter_index &&
    selected.source_sha256 && report.source_sha256 === selected.source_sha256)
  const promotion = gate?.promotion ?? selected.promotion
  const skillDecision = promotion?.stage === "verified_main" ? "Adopted into the skill library"
    : promotion?.stage === "candidate" ? "Candidate in the skill library"
    : promotion?.stage?.replaceAll("_", " ") || "No decision recorded"
  const cause = baseline?.attribution
  const next = !active ? "Set this revision active to run checks."
    : !execution ? "Open Python and choose Execute policy to collect task evidence."
    : !execution.task_passed ? "Inspect the verifier and failure detail before revising."
    : !gate ? "Choose Verify 3 seeds to check this revision across layouts."
    : gate.passed_seeds.length < gate.seeds.length ? "Inspect the failing seeds before refining."
    : "Review the skill decision before starting another revision."

  async function copyDebugBundle() {
    const bundle = {
      task_id: evo.task_id,
      evidence_source: selected!.execution?.evidence_source ?? null,
      kb_branch: evo.kb_branch ?? null,
      iter_index: selected!.iter_index,
      origin: selected!.origin,
      source_sha256: selected!.source_sha256 ?? null,
      llm_call_id: matchedCallId ?? null,
      ast_check: selected!.ast_check ?? null,
      attribution: selected!.attribution ?? null,
      execution: selected!.execution ?? null,
      journal_entries: selected!.journal_entries ?? [],
      recent_session_events: trainingLogs.slice(-25),
    }
    try {
      await navigator.clipboard.writeText(JSON.stringify(bundle, null, 2))
      setCopiedTrace(true)
      setTimeout(() => setCopiedTrace(false), 1500)
    } catch {}
  }

  return (
    <div ref={section} id="policy-revisions" tabIndex={-1} className="space-y-2">
      <Tabs defaultValue="comparison" className="space-y-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <ItemSwitcher value={String(selected.iter_index)} onValueChange={(value) => setParams({ revision: value })}
            label="Revision" className="h-7 w-fit min-w-36 font-mono text-xs"
            options={evo.iterations.map(item => ({ value: String(item.iter_index), label: `Rev ${item.iter_index} · ${item.origin}` }))}
          />
          {attr?.layer && attr.layer !== "none" && (
            <span className="tag font-mono">
              {attr.layer}{attr.code ? ` · ${attr.code}` : ""}
            </span>
          )}


          <div className="ml-auto flex flex-wrap items-center gap-1">
            {active ? (
              <>
                <Button
                  size="xs"
                  variant={execution?.task_passed && !gate ? "default" : "outline"}
                  disabled={disabled || hostReserved}
                  onClick={() => command("evolve/verify_seeds", { task_id: evo.task_id, seeds: [0, 1, 2], iter_index: selected.iter_index, source_sha256: selected.source_sha256 })}
                >
                  Verify 3 seeds
                </Button>
                <Button
                  size="xs"
                  variant="outline"
                  disabled={disabled || hostReserved || !selected.execution?.task_passed}
                  onClick={() => command("evolve/optimize_speed", {})}
                >
                  Optimize
                </Button>
              </>
            ) : (
              <Button
                size="xs"
                variant="outline"
                disabled={disabled}
                onClick={() => command("evolve/select", { iter_index: selected.iter_index })}
              >
                Set active
              </Button>
            )}
          </div>
        </div>

          <TabsList className="h-auto flex-wrap">
            <TabsTrigger value="comparison" className="text-xs">Overview</TabsTrigger>
            <TabsTrigger value="policy" className="text-xs">
              Python
            </TabsTrigger>
            <TabsTrigger value="diff" className="text-xs">
              Diff
            </TabsTrigger>
            <TabsTrigger value="subroutines" className="text-xs">
              Subroutines
            </TabsTrigger>
            <TabsTrigger value="verification" className="text-xs">
              Verify
            </TabsTrigger>
          </TabsList>

        <TabsContent value="comparison" className="space-y-3 text-sm">
          {!evo.busy && !hostReserved && <p className="font-medium">{next}</p>}
          <table className="w-full text-left text-xs tabular-nums">
            <thead><tr className="border-b text-muted-foreground">
              <th scope="col" className="py-2 font-medium">Run evidence</th>
              {baseline && <th scope="col">Baseline · Rev {baseline.iter_index}</th>}
              <th scope="col">Selected · Rev {selected.iter_index}</th>
            </tr></thead>
            <tbody>
              {[
                ["Development run", verdict(baseline?.task_passed, baseline?.verify_result?.status), verdict(execution?.task_passed, execution?.verify_result?.status)],
                ["Evidence source", baseline?.evidence_source, execution?.evidence_source],
                ["Wall time", baseline?.wall_s != null && baseline.wall_s + " s", execution?.wall_s != null && execution.wall_s + " s"],
                ["Host calls", baseline?.call_count, execution?.methods?.length],
              ].map(([label, before, after]) => <tr key={String(label)} className="border-b">
                <th scope="row" className="py-1.5 font-normal text-muted-foreground">{label}</th>
                {baseline && <td>{before === false ? "—" : before ?? "—"}</td>}
                <td>{after === false ? "—" : after ?? "—"}</td>
              </tr>)}
            </tbody>
          </table>
          {!baseline && <p className="muted">No recorded baseline for comparison.</p>}
          {baselineRevision && <button className="text-xs underline" onClick={() => setParams({revision: String(baselineRevision.iter_index)})}>Inspect baseline revision</button>}
          {cause?.layer && cause.layer !== "none" && <p>Baseline failure · {cause.summary || cause.code || cause.layer}</p>}
          {execution?.verify_result?.detail && <p>{execution.verify_result.detail}</p>}
          <div className="space-y-1 border-l-2 border-primary/50 pl-3">
            <p><strong>Multi-seed verification</strong> · {gate
              ? `${gate.passed_seeds.length}/${gate.seeds.length} passed · ${gate.evidence_source || "source unrecorded"}`
              : "No check recorded for this revision"}</p>
            {gate && <details className="text-xs"><summary className="cursor-pointer">Seed results</summary>
              {gate.results.map(row => <p key={row.seed}>Seed {row.seed} · {row.passed ? "Passed" : "Failed"} · {row.detail}</p>)}
            </details>}
            <p>Skill decision · {skillDecision}</p>
            {selected.pareto_decision && <p>Refinement {selected.pareto_decision.accepted ? "accepted" : "declined"} · {selected.pareto_decision.detail || selected.pareto_decision.reason_code}</p>}
          </div>
        </TabsContent>

        <TabsContent value="policy" forceMount className="mt-1 data-[state=inactive]:hidden">
          {active ? (
            <PolicyEditor
              key={`${evo.task_id}:${selected.iter_index}:${selected.source}`}
              hostReserved={hostReserved}
              source={selected.source}
              taskId={evo.task_id}
              disabled={disabled}
            />
          ) : (
            <CodeView code={selected.source} lang="python" className="max-h-[28rem]" />
          )}
        </TabsContent>
        <TabsContent value="diff" className="mt-1">
          {selected.unified_diff ? <CodeView code={selected.unified_diff} lang="diff" className="max-h-[28rem]" /> : <EmptyState compact message="No diff recorded." />}
        </TabsContent>
        <TabsContent value="subroutines" className="mt-1">
          {selected.subroutines == null ? <EmptyState compact message="No subroutines recorded." /> : <CodeView code={JSON.stringify(selected.subroutines, null, 2)} lang="json" className="max-h-[28rem]" />}
        </TabsContent>
        <TabsContent value="verification" className="mt-1">
          <StructuredVerification selected={selected} evo={evo} />
          <div className="flex flex-wrap gap-2">
            {matchedCallId != null && (
              <Button asChild size="xs" variant="ghost" className="font-mono text-2xs" title="Inspect LLM prompt and response for this revision">
                <Link to={`/diagnostics?model=${matchedCallId}`}>Model #{matchedCallId}</Link>
              </Button>
            )}
            {matchedRun && (
              <Button asChild size="xs" variant="ghost" className="font-mono text-2xs" title="Inspect full execution snapshot">
                <Link to={`/diagnostics?run=${matchedRun.run_index}`}>Run #{matchedRun.run_index}</Link>
              </Button>
            )}
            <Button
              type="button"
              size="xs"
              variant="ghost"
              className="text-2xs text-muted-foreground"
              title="Copy JSON debug trace bundle for this revision"
              onClick={() => void copyDebugBundle()}
            >
              {copiedTrace ? <IconCheck size={12} /> : <IconCopy size={12} />}
              {copiedTrace ? "Copied" : "Trace"}
            </Button>
          </div>
        </TabsContent>
      </Tabs>
    </div>
  )
}

function useElapsedSeconds(active: boolean, startedIso?: string) {
  const [elapsed, setElapsed] = useState(0)
  const fallbackStart = useRef<number>(Date.now())

  useEffect(() => {
    if (!active) {
      setElapsed(0)
      return
    }
    const parsed = startedIso ? Date.parse(startedIso) : NaN
    const anchor = Number.isFinite(parsed) ? parsed : Date.now()
    fallbackStart.current = anchor
    const tick = () => setElapsed(Math.max(0, Math.floor((Date.now() - fallbackStart.current) / 1000)))
    tick()
    const timer = setInterval(tick, 1000)
    return () => clearInterval(timer)
  }, [active, startedIso])

  return elapsed
}

const CORRECTION_DISPOSITIONS: { value: HitlCorrectionRecord["disposition"]; label: string }[] = [
  { value: "skill_defect", label: "Skill defect → regression test" },
  { value: "robot_recovery_defect", label: "Physical disturbance → self-correction" },
  { value: "order_override", label: "Order override → ignore" },
  { value: "clarification_needed", label: "Ambiguous scene → learn to ask" },
]

function OperatorInterventionsInbox({ evoBusy }: { evoBusy: boolean }) {
  const { hostEpoch, refreshWorkspace } = useWorkspace()
  const { hash } = useLocation()
  const [rev, setRev] = useState(0)
  const [busy, setBusy] = useState(false)
  const [feedback, setFeedback] = useState<string | null>(null)
  const execRead = useRead<ExecutionHitlState>("execution/state", rev, 4000, hostEpoch, { keepPrevious: true })
  const exec = execRead?.data
  const corrections = exec?.corrections ?? []
  const unresolved = exec?.unresolved_skill_defects ?? 0

  if (corrections.length === 0 && !feedback) return null

  async function postExec(subpath: string, payload: object) {
    setBusy(true)
    setFeedback(null)
    try {
      const res = await request<{ ok?: boolean; status?: string; detail?: string; error?: string }>("execution/" + subpath, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
      if (res && (res.ok === false || res.status === "busy" || res.status === "unavailable" || Boolean(res.error))) {
        setFeedback(res.detail || res.error || `Request declined (${res.status || "rejected"}).`)
      }
      invalidateReadCache("execution/state")
      invalidateReadCache("evolve/state")
      invalidateReadCache("kb/")
      setRev((v) => v + 1)
      refreshWorkspace()
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <details
      id="interventions"
      className="rounded-lg border bg-card px-3 py-2"
      open={unresolved > 0 || Boolean(feedback) || hash === "#interventions" || undefined}
    >
      <summary className="flex cursor-pointer flex-wrap items-center justify-between gap-2 text-xs font-semibold text-foreground">
        <span>
          Operator interventions ({corrections.length})
          {unresolved > 0 ? <span className="ml-1.5 font-normal text-warning">· {unresolved} open</span> : null}
        </span>
        <Button
          type="button"
          size="xs"
          disabled={unresolved === 0 || evoBusy || Boolean(exec?.compiler_busy) || busy}
          onClick={(e) => {
            e.preventDefault()
            e.stopPropagation()
            void postExec("compile_correction", { verify_seeds: [0, 1], control_tasks: ["pick_and_place_zone"] })
          }}
        >
          <IconSparkles size={12} />
          {exec?.compiler_busy ? "Compiling…" : "Compile & verify skill"}
        </Button>
      </summary>

      <div className="mt-2 space-y-2 text-xs">
        {feedback && (
          <div role="alert" className="notice notice-warning flex items-center justify-between gap-2">
            <span>{feedback}</span>
            <Button type="button" size="xs" variant="ghost" onClick={() => setFeedback(null)}>
              Dismiss
            </Button>
          </div>
        )}
        {exec?.last_hitl_compile_report && (
          <div className="rounded-md border bg-muted/40 p-2 space-y-1">
            <p className="font-medium">
              Unaided replay:{" "}
              {exec.last_hitl_compile_report.resolved
                ? "PASS — 0 human interventions & 0 online LLM calls"
                : exec.last_hitl_compile_report.detail || "Unresolved — candidate failed one or more unaided checks"}
            </p>
            <ul className="space-y-0.5 font-mono text-2xs text-muted-foreground">
              {(exec.last_hitl_compile_report.trials ?? []).map((t, idx) => (
                <li key={idx}>
                  [{t.passed_unaided ? "PASS" : "FAIL"}] {t.role} · {t.task_id} (seed {t.seed})
                </li>
              ))}
            </ul>
          </div>
        )}

        {corrections.slice(0, 6).map((rec) => {
          const prop =
            rec.pre_intervention?.proposed_call?.inferred_zone_id ||
            rec.pre_intervention?.proposed_call?.inferred_target_id ||
            rec.pre_intervention?.proposed_call?.tool ||
            "none"
          const chosen =
            rec.intervention?.selected_zone_id ||
            rec.intervention?.selected_target_id ||
            rec.intervention?.grasped_object_id ||
            "manual"
          return (
            <div key={rec.correction_id} className="flex flex-wrap items-center justify-between gap-2 rounded-md border p-2">
              <div className="min-w-0 space-y-0.5">
                <p className="truncate font-mono font-medium">
                  {rec.task_id} · `{prop}` → `{chosen}`
                </p>
                <p className="text-2xs text-muted-foreground">
                  {rec.resolved ? "Resolved (0-intervention verified)" : "Open"}
                  {rec.pre_intervention?.interference_events?.length
                    ? ` · disturbances: ${rec.pre_intervention.interference_events.map((e) => e.kind).join(", ")}`
                    : ""}
                </p>
              </div>
              <ItemSwitcher
                value={rec.disposition}
                onValueChange={(nextDisp) =>
                  void postExec("classify_correction", { correction_id: rec.correction_id, disposition: nextDisp })
                }
                label="Disposition"
                disabled={busy || evoBusy}
                className="h-6 text-2xs"
                options={CORRECTION_DISPOSITIONS}
              />
            </div>
          )
        })}
      </div>
    </details>
  )
}

function RunEvidence({ evo, elapsedSec, hostReserved }: { evo: Evolution; elapsedSec: number; hostReserved: boolean }) {
  const { trainingLogs } = useWorkspace()
  const [params, setParams] = useSearchParams()
  const probes = evo.exploration_findings ?? []
  const runs = evo.executed_runs ?? []
  const latestRun = runs.at(-1)
  const selectedIter =
    evo.iterations.find((item) => String(item.iter_index) === params.get("revision")) ??
    evo.iterations[evo.active_iter_index] ??
    evo.iterations.at(-1)
  const activeIter = evo.iterations[evo.active_iter_index] ?? evo.iterations.at(-1)
  const pendingLlm = evo.pending_llm_call ?? null
  const completedLlmCount = evo.llm_calls?.length ?? 0
  const summary = evo.step_value_summary
  const mcpCallsCount =
    (summary.explore_mcp_calls ?? probes.reduce((acc, p) => acc + p.methods_called.length, 0)) +
    runs.filter(r => !r.stage.startsWith("01_explore_r")).reduce((acc, r) => acc + (r.methods?.length ?? 0), 0)
  const refusalsCount = summary.explore_refusals_found ?? probes.reduce((acc, p) => acc + (p.limit_refusals?.length ?? 0), 0)
  const astBlocksCount = summary.ast_blocked_iters ?? 0
  const hasArtifacts = probes.length > 0 || evo.iterations.length > 0
  const hasBudgetActivity = evo.busy || hasArtifacts || completedLlmCount > 0 || runs.length > 0
  const stageKind = pendingLlm
    ? "LLM synthesis"
    : evo.phase === "exploring"
      ? "Host exploration"
      : evo.phase === "executing"
        ? "MCP actuation"
        : evo.phase === "verifying"
          ? "Verification"
          : evo.phase === "synthesizing"
            ? "Policy compile"
            : evo.busy
              ? evo.phase
              : ""
  const runningScript = evo.busy
    ? evo.busy_detail ||
      (evo.phase === "exploring"
        ? `Exploring probe r${probes.length + 1}`
        : evo.phase === "executing" && activeIter
          ? `Executing rev ${activeIter.iter_index} (${activeIter.origin})`
          : evo.phase)
    : latestRun
      ? `Last: ${latestRun.stage} (#${latestRun.run_index})`
      : activeIter
        ? `Draft: rev ${activeIter.iter_index} (${activeIter.origin})`
        : evo.phase === "idle" ? "Idle" : evo.phase

  if (params.get("evidence") === "executed" && latestRun) {
    const id = params.get("run") ?? String(latestRun.run_index)
    return <Navigate replace to={`/diagnostics?run=${encodeURIComponent(id)}`} />
  }

  return (
    <section
      className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto pr-0.5"
      aria-label="Training workflow artifacts and activity"
    >
      <LiveRunMonitor evo={evo} elapsedSec={elapsedSec} />
      <Exploration evo={evo} revision={selectedIter} />
      {/* 2. Selected revision inspector: Python, Diff, Subroutines, Verify + Hardening */}
      {evo.iterations.length > 0 && (
        <div className="rounded-lg border bg-card p-3">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold text-foreground">
              Revision review
            </h2>
            {evo.kb_branch && (
              <span className="truncate font-mono text-2xs text-muted-foreground" title={evo.kb_branch}>
                {evo.kb_branch}
              </span>
            )}
          </div>
          <RevisionEvidence evo={evo} hostReserved={hostReserved} />
        </div>
      )}

      <OperatorInterventionsInbox evoBusy={Boolean(evo.busy)} />
      {(evo.iterations.length > 1 || summary.last_multiseed || summary.first_pass_wall_s != null || summary.optimized_iter != null) && (
        <details className="rounded-lg border bg-card px-3 py-2">
          <summary className="cursor-pointer text-xs font-medium">Run history and checks</summary>
          {evo.iterations.length > 1 && (
            <PerformanceConvergence
              evo={evo} selectedIterIndex={selectedIter?.iter_index} elapsedSec={elapsedSec}
              onSelectIter={(iterIndex) => setParams(current => {
                current.delete("probe")
                current.set("revision", String(iterIndex))
                return current
              })}
            />
          )}
          <HardeningResults evo={evo} />
        </details>
      )}

      {/* 4. Closed-loop trace & execution log */}
      <details
        className="rounded-lg border bg-card px-3 py-2"
      >
        <summary className="flex cursor-pointer items-center justify-between gap-2 text-xs font-medium text-foreground">
          <span className="inline-flex min-w-0 items-center gap-2">
            <span className="status-dot shrink-0" data-busy={evo.busy} data-online={evo.busy || Boolean(latestRun)} aria-hidden />
            <span className="truncate">
              Closed-loop trace <span className="font-normal text-muted-foreground">· {runningScript}</span>
            </span>
          </span>
          <span className="shrink-0 font-mono text-2xs font-normal text-muted-foreground tabular-nums">
            {evo.busy
              ? `${stageKind} · ${elapsedSec}s`
              : !hasArtifacts
                ? "Ready"
                : `${trainingLogs.length} events${runs.length ? ` · ${runs.length} runs` : ""}`}
          </span>
        </summary>
        <div className="mt-2 space-y-2">
          {hasBudgetActivity && (
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b pb-1.5 font-mono text-2xs text-muted-foreground tabular-nums">
              <span>
                LLM <strong className="font-medium text-foreground">{completedLlmCount}</strong>
                {pendingLlm ? <span className="text-primary"> (+1 live)</span> : null}
              </span>
              <span>
                MCP <strong className="font-medium text-foreground">{mcpCallsCount}</strong>
              </span>
              <span>
                Runs <strong className="font-medium text-foreground">{runs.length}</strong>
              </span>
              {refusalsCount > 0 && (
                <span className="text-warning">
                  Refusals <strong>{refusalsCount}</strong>
                </span>
              )}
              {astBlocksCount > 0 && (
                <span className="text-warning">
                  AST blocked <strong>{astBlocksCount}</strong>
                </span>
              )}
            </div>
          )}

          {latestRun && (
            <div className="flex flex-wrap items-center gap-1.5 border-b pb-1.5 text-2xs">
              <span className="text-muted-foreground">Snapshots:</span>
              {runs.slice().reverse().slice(0, 6).map((run) => (
                <Link
                  key={run.run_index}
                  className="tag font-mono hover:underline"
                  to={`/diagnostics?run=${run.run_index}`}
                >
                  #{run.run_index} {run.stage}
                </Link>
              ))}
            </div>
          )}
          <EventLogView
            events={trainingLogs}
            compact={hasArtifacts}
            emptyMessage="Ready to explore or run the selected scenario."
          />
        </div>
      </details>
    </section>
  )
}

export function Train() {
  const { evo, evolutionLoading, trainingLogs, hostEpoch } = useWorkspace()
  const execution = useRead<ExecutionHitlState>("execution/state", 0, 4000, hostEpoch, { keepPrevious: true })
  const hostReserved = executionReservesHost(execution?.data)
  const elapsedSec = useElapsedSeconds(Boolean(evo?.busy), evo?.pending_llm_call?.started_utc)
  return (
    <>
      {evo ? (
        <div className="work-stack mx-auto w-full max-w-5xl gap-3 p-2 sm:p-3">
          <TrainToolbar evo={evo} hostReserved={hostReserved} />
          <RunEvidence evo={evo} elapsedSec={elapsedSec} hostReserved={hostReserved} />
        </div>
      ) : evolutionLoading ? (
        <LoadingState label="Loading training workspace" />
      ) : trainingLogs.length > 0 ? <EventLogView events={trainingLogs} /> : null}
    </>
  )
}
