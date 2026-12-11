import { useEffect, useId, useRef, useState } from "react"
import { Link, Navigate, useSearchParams } from "react-router"
import {
  IconAdjustmentsHorizontal,
  IconPlayerPlay,
  IconPlayerSkipForward,
  IconPlayerStop,
  IconRotate,
} from "@tabler/icons-react"
import { EventLogView } from "../../components/event-log-view"
import { Exploration } from "../../components/exploration"
import { ItemSwitcher } from "../../components/item-switcher"
import { PerformanceConvergence } from "../../components/iteration-timeline"
import { LiveRunMonitor } from "../../components/live-run-monitor"
import { LoadingState } from "../../components/loading-state"
import { ProviderLogo } from "../../components/provider-logo"
import { ScenarioSwitcher } from "../../components/scenario-switcher"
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
} from "../../components/ui/alert-dialog"
import { Button } from "../../components/ui/button"
import { SimpleTooltip } from "../../components/ui/tooltip"
import { agentLabel, modelLabel, useRead, type Evolution, type ModelCatalog } from "../../lib/api"
import { useWorkspace } from "../../workspace"
import { OperatorInterventionsInbox, RevisionEvidence } from "./RevisionInspector"
import { HardeningResults } from "./RevisionVerificationPanel"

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
          <AlertDialogDescription>Restore default state on the {source} host.</AlertDialogDescription>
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
  return (
    <div className="text-xs leading-relaxed">
      <div id={id} className={expanded ? undefined : "max-h-[2lh] overflow-hidden"}>
        <p ref={paragraph} className="whitespace-pre-wrap wrap-anywhere text-muted-foreground">
          {text}
        </p>
      </div>
      {long && (
        <button
          type="button"
          aria-controls={id}
          aria-expanded={expanded}
          className="mt-1 rounded-sm font-medium text-foreground hover:underline focus-visible:outline-ring"
          onClick={() => setExpanded((value) => !value)}
        >
          {expanded ? "Show less" : "Show full instruction"}
        </button>
      )}
    </div>
  )
}

function describeRoute(evo: Evolution): { label: string; detail: string } {
  const latest = evo.iterations[evo.active_iter_index] ?? evo.iterations.at(-1)
  const path = latest?.execution?.route_path || ""
  const layer = latest?.attribution?.layer || ""
  if (path.includes("path_0")) return { label: "Path 0", detail: "Reconcile or reobserve. The skill stays frozen." }
  if (path.includes("path_2") || layer === "infrastructure" || layer === "perception" || layer === "device") {
    return { label: "Path 2", detail: "A component contract failed. Evolution stops." }
  }
  if (path.includes("quarantine")) return { label: "Quarantined", detail: "Held-out evidence stays out of Stage 1." }
  if (path.includes("objective") || latest?.execution?.task_passed) {
    return { label: "Objective satisfied", detail: "Gate 2 can freeze this skill." }
  }
  if (path.includes("path_1") || layer === "policy") {
    return { label: "Path 1", detail: "Repair stays on seen_dev, inside the budget." }
  }
  if (!evo.iterations.length) return { label: "Ready", detail: "One Run evolves on seen_dev and freezes only after Gate 2." }
  return { label: "Route pending", detail: "The latest iteration has no path yet." }
}

function Stage1Charter({ evo, rounds, seed }: { evo: Evolution; rounds: number; seed: number }) {
  const route = describeRoute(evo)
  return (
    <section aria-label="Stage 1 charter" className="rounded-lg border bg-card px-3 py-2 text-xs">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="font-medium text-foreground">Stage 1 · seen_dev</span>
        <span className="rounded bg-primary/15 px-1.5 py-0.5 font-mono text-2xs text-primary">{route.label}</span>
        <span className="font-mono text-2xs text-muted-foreground">
          {evo.task_id || "no task"} · seed {seed}
        </span>
      </div>
      <p className="mt-1 leading-relaxed text-muted-foreground">
        P0 stays closed: sandbox, duplicate motion, unreconciled unknowns, and actuation after a perception block.
        Budget {rounds} explore rounds · 6 iterations · 80 calls per episode · 0 interventions. {route.detail}
      </p>
    </section>
  )
}

function TrainToolbar({ evo, hostReserved }: { evo: Evolution; hostReserved: boolean }) {
  const { pending, canStop, command, scenario, runProfile, setRunProfile } = useWorkspace()
  const [params, setParams] = useSearchParams()
  const { task, instruction, rounds, active } = scenario
  const catalog = useRead<ModelCatalog>("settings/models", 0, 0, undefined, { staleTime: 30_000 })
  const models = (catalog?.data?.providers ?? []).flatMap((agent) =>
    agent.models
      .filter((model) => model.enabled || (active && model.profiles.some((p) => p.id === evo.model_profile)))
      .map((model) => ({ ...model, provider: agent.provider, providerName: agentLabel(agent.provider, agent.label) }))
  )
  const profiles = models.flatMap((model) => model.profiles)
  const profile = active
    ? profiles.find((p) => p.id === evo.model_profile)
    : (profiles.find((p) => p.id === runProfile) ??
      profiles.find((p) => p.id === catalog?.data?.preferred) ??
      profiles.find((p) => p.reasoning_effort === "medium") ??
      profiles[0])
  const model = models.find((item) => item.profiles.some((p) => p.id === profile?.id))
  const setup = {
    ...(!active && profile ? { model_profile: profile.id } : {}),
    task_id: task,
    task_instruction: instruction,
    explore_rounds: rounds,
    ...(!active && scenario.selected
      ? { scenario_id: scenario.selected.id, scenario_revision: scenario.selected.revision }
      : {}),
  }

  const pinned = params.has("revision") || params.has("probe")
  return (
    <section className="shrink-0 space-y-1.5" aria-label="Scenario controls and run status">
      <h1 className="sr-only">Policy training &amp; skill distillation</h1>
      <div className="flex flex-wrap items-center gap-1.5">
        {!active && !evo.scenarios?.length ? (
          <Link to="/settings/scenario" className="flex-1 text-sm underline">
            Add a scenario in Settings
          </Link>
        ) : (
          <ScenarioSwitcher
            scenarios={evo.scenarios ?? []}
            selected={scenario.selected?.id}
            label={((active ? (evo.task_profiles[task] ?? task) : scenario.selected?.name) || "Choose scenario").replaceAll(
              "->",
              "→"
            )}
            disabled={active || pending}
            onChange={(nextId) => {
              scenario.selectTask(nextId)
              const nextSc = (evo.scenarios ?? []).find((s) => s.id === nextId)
              if (nextSc?.readonly_leaderboard && !hostReserved && !active) {
                void command("execution/reset_task", { task_id: nextSc.task_id, seed: nextSc.default_seed ?? 0 })
              }
            }}
          />
        )}
        <div className="flex flex-wrap items-center gap-1">
          {!active && (
            <Button
              size="xs"
              disabled={hostReserved || pending || !instruction.trim() || (!active && !profile)}
              onClick={() =>
                command("run/loop", {
                  ...setup,
                  max_iters: 6,
                  fresh: true,
                  entry: "primitives",
                  split_kind: "seen_dev",
                  seed: scenario.selected?.default_seed ?? 0,
                })
              }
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
                  <AlertDialogAction onClick={() => void command("evolve/reset", {})}>New run</AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
          )}
          <ResetScenario hostReserved={hostReserved} />
          <SimpleTooltip content="Scenario settings">
            <Button asChild size="icon-xs" variant="ghost">
              <Link to="/settings/scenario" aria-label="Scenario configuration">
                <IconAdjustmentsHorizontal size={15} />
              </Link>
            </Button>
          </SimpleTooltip>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        {model && profile ? (
          <>
            <ItemSwitcher
              fitContent
              label="Run model"
              className="h-7 max-w-full"
              disabled={active || pending}
              options={models.map((m) => ({
                value: m.key,
                label: modelLabel(m.provider, m.label),
                description: m.providerName,
                icon: <ProviderLogo provider={m.provider} />,
              }))}
              value={model.key}
              onValueChange={(key) => {
                const choices = models.find((m) => m.key === key)!.profiles
                setRunProfile(
                  (
                    choices.find((p) => p.reasoning_effort === profile.reasoning_effort) ??
                    choices.find((p) => p.reasoning_effort === "medium") ??
                    choices[0]
                  ).id
                )
              }}
            />
            {profile.reasoning_effort !== "default" && (
              <ItemSwitcher
                label="Reasoning effort"
                className="h-7"
                disabled={active || pending || model.profiles.length < 2}
                value={profile.id}
                options={model.profiles.map((p) => ({ value: p.id, label: p.reasoning_effort }))}
                onValueChange={setRunProfile}
              />
            )}
          </>
        ) : active && evo.model_profile ? (
          <span className="muted">
            {evo.model_profile
              .split("/")
              .map((part, i) => (i === 0 ? agentLabel(part) : part))
              .join(" · ")}
          </span>
        ) : !catalog ? (
          <LoadingState label="Checking models" />
        ) : (
          <Link className="text-xs underline" to="/settings/models">
            {catalog.error || "Enable models in Settings"}
          </Link>
        )}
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

      {instruction.trim() && <ScenarioInstruction key={instruction} text={instruction} />}

      {hostReserved && (
        <p className="text-sm">
          Execution is using this host.{" "}
          <Link to="/execution" className="font-medium underline">
            View the job
          </Link>
        </p>
      )}
      {evo.busy ? (
        <p role="status" className="text-xs text-muted-foreground">
          {evo.busy_detail || evo.phase}
        </p>
      ) : (
        !hostReserved &&
        active &&
        !evo.iterations.length && (
          <p className="text-xs text-muted-foreground">No revision yet. Continue the run to generate a policy.</p>
        )
      )}
    </section>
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
    fallbackStart.current = Number.isFinite(parsed) ? parsed : Date.now()
    const tick = () => setElapsed(Math.max(0, Math.floor((Date.now() - fallbackStart.current) / 1000)))
    tick()
    const timer = setInterval(tick, 1000)
    return () => clearInterval(timer)
  }, [active, startedIso])

  return elapsed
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
    runs.filter((r) => !r.stage.startsWith("01_explore_r")).reduce((acc, r) => acc + (r.methods?.length ?? 0), 0)
  const refusalsCount = summary.explore_refusals_found ?? probes.reduce((acc, p) => acc + (p.limit_refusals?.length ?? 0), 0)
  const astBlocksCount = summary.ast_blocked_iters ?? 0
  const hasArtifacts = probes.length > 0 || evo.iterations.length > 0
  const hasBudgetActivity = evo.busy || hasArtifacts || completedLlmCount > 0 || runs.length > 0

  if (params.get("evidence") === "executed" && latestRun) {
    const id = params.get("run") ?? String(latestRun.run_index)
    return <Navigate replace to={`/audit?run=${encodeURIComponent(id)}`} />
  }

  return (
    <section className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto pr-0.5" aria-label="Training workflow artifacts and activity">
      <LiveRunMonitor evo={evo} elapsedSec={elapsedSec} />
      <Exploration evo={evo} revision={selectedIter} />
      {evo.iterations.length > 0 && (
        <div className="rounded-lg border bg-card p-3">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold text-foreground">Revision review</h2>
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
              evo={evo}
              selectedIterIndex={selectedIter?.iter_index}
              elapsedSec={elapsedSec}
              onSelectIter={(iterIndex) =>
                setParams((current) => {
                  current.delete("probe")
                  current.set("revision", String(iterIndex))
                  return current
                })
              }
            />
          )}
          <HardeningResults evo={evo} />
        </details>
      )}

      <details className="rounded-lg border bg-card px-3 py-2">
        <summary className="flex cursor-pointer items-center justify-between gap-2 text-xs font-medium text-foreground">
          <span className="inline-flex min-w-0 items-center gap-2">
            <span className="status-dot shrink-0" data-busy={evo.busy} data-online={evo.busy || Boolean(latestRun)} aria-hidden />
            <span className="truncate">
              Closed-loop trace{" "}
              <span className="font-normal text-muted-foreground">
                ·{" "}
                {evo.busy
                  ? evo.busy_detail || evo.phase
                  : latestRun
                    ? `Last: ${latestRun.stage} (#${latestRun.run_index})`
                    : activeIter
                      ? `Draft: rev ${activeIter.iter_index}`
                      : "Idle"}
              </span>
            </span>
          </span>
          <span className="shrink-0 font-mono text-2xs font-normal text-muted-foreground tabular-nums">
            {evo.busy ? `${elapsedSec}s` : !hasArtifacts ? "Ready" : `${trainingLogs.length} events`}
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
              {refusalsCount > 0 && <span className="text-warning">Refusals <strong>{refusalsCount}</strong></span>}
              {astBlocksCount > 0 && <span className="text-warning">AST blocked <strong>{astBlocksCount}</strong></span>}
            </div>
          )}
          {latestRun && (
            <div className="flex flex-wrap items-center gap-1.5 border-b pb-1.5 text-2xs">
              <span className="text-muted-foreground">Snapshots:</span>
              {runs.slice().reverse().slice(0, 6).map((run) => (
                <Link key={run.run_index} className="tag font-mono hover:underline" to={`/audit?run=${run.run_index}`}>
                  #{run.run_index} {run.stage}
                </Link>
              ))}
            </div>
          )}
          <EventLogView events={trainingLogs} compact={hasArtifacts} emptyMessage="Ready to explore or run the selected scenario." />
        </div>
      </details>
    </section>
  )
}

export function SkillDistillPanel({ hostReserved }: { hostReserved: boolean }) {
  const { evo, evolutionLoading, trainingLogs, scenario } = useWorkspace()
  const elapsedSec = useElapsedSeconds(Boolean(evo?.busy), evo?.pending_llm_call?.started_utc)
  return (
    <>
      {evo ? (
        <div className="work-stack gap-3">
          <Stage1Charter
            evo={evo}
            rounds={scenario.rounds || evo.explore_rounds || 2}
            seed={scenario.selected?.default_seed ?? 0}
          />
          <TrainToolbar evo={evo} hostReserved={hostReserved} />
          <RunEvidence evo={evo} elapsedSec={elapsedSec} hostReserved={hostReserved} />
        </div>
      ) : evolutionLoading ? (
        <LoadingState label="Loading training workspace" />
      ) : trainingLogs.length > 0 ? (
        <EventLogView events={trainingLogs} />
      ) : null}
    </>
  )
}
