import { ProviderLogo } from "./components/provider-logo"
import { ScenarioSwitcher } from "./components/scenario-switcher"
import { EmptyState } from "./components/empty-state"
import { LoadingState } from "./components/loading-state"
import { IntentJournal } from "./components/intent-journal"
import { CodeView } from "./components/code-view"
import { Link, Navigate, useLocation, useSearchParams } from "react-router"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs"
import { useEffect, useId, useRef, useState } from "react"
import {
  IconAdjustmentsHorizontal,
  IconArrowRight,
  IconCheck,
  IconAlertTriangle,
  IconLock,
  IconPlayerPlay,
  IconPlayerSkipForward,
  IconPlayerStop,
  IconRotate,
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
import { agentLabel, modelLabel, useRead, type ModelCatalog, type Evolution, type SkillPromotion } from "./lib/api"
import { useWorkspace } from "./workspace"

function ResetScenario() {
  const { pending, command, host, evo } = useWorkspace()
  const source = host?.evidence_source
  if (source !== "simulator" && source !== "fixture") return null
  const disabled = pending || !evo || evo.busy || host?.run_state?.running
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

function TrainToolbar({ evo }: { evo: Evolution }) {
  const { pending, canStop, command, scenario } = useWorkspace()
  const [params, setParams] = useSearchParams()
  const { task, instruction, rounds, active } = scenario
  const catalog = useRead<ModelCatalog>("settings/models")
  const [choice, setChoice] = useState("")
  useEffect(() => { if (active) setChoice("") }, [active])
  const models = (catalog?.data?.providers ?? []).flatMap(agent =>
    agent.models.filter(model => model.enabled || (active && model.profiles.some(p => p.id === evo.model_profile)))
      .map(model => ({...model, provider: agent.provider, providerName: agentLabel(agent.provider, agent.label)})))
  const profiles = models.flatMap(model => model.profiles)
  const profile = active ? profiles.find(p => p.id === evo.model_profile)
    : profiles.find(p => p.id === choice) ?? profiles.find(p => p.id === catalog?.data?.preferred)
      ?? profiles.find(p => p.reasoning_effort === "medium") ?? profiles[0]
  const model = models.find(item => item.profiles.some(p => p.id === profile?.id))
  const setup = {
    ...(!active && profile ? {model_profile: profile.id} : {}),
    task_id: task, task_instruction: instruction, explore_rounds: rounds,
    ...(!active && scenario.selected ? { scenario_id: scenario.selected.id, scenario_revision: scenario.selected.revision } : {}),
  }

  const probes = evo.exploration_findings ?? []
  const pinned = params.has("revision") || params.has("probe")
  const promotedSkill = evo.available_skills?.find(
    (s) => s.skill_name === task && ["active", "advisory_sim_prior", "candidate"].includes(s.status)
  )

  return (
    <section className="shrink-0 space-y-1.5" aria-label="Scenario controls and run status">
      <div className="flex flex-wrap items-center gap-1.5">
        {!active && !evo.scenarios?.length ? (
          <Link to="/settings/scenario" className="flex-1 text-sm underline">Add a scenario in Settings</Link>
        ) : (
          <ScenarioSwitcher scenarios={evo.scenarios ?? []} selected={scenario.selected?.id}
            label={((active ? evo.task_profiles[task] ?? task : scenario.selected?.name) || "Choose scenario").replaceAll("->", "→")}
            disabled={active || pending} onChange={scenario.selectTask} />
        )}
        <div className="flex flex-wrap items-center gap-1">
          {!active && (
            <Button
              size="xs"
              disabled={pending || !instruction.trim() || (!active && !profile)}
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
              disabled={pending || !instruction.trim() || (!active && !profile)}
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
          <ResetScenario />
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
              setChoice((choices.find(p => p.reasoning_effort === profile.reasoning_effort)
                ?? choices.find(p => p.reasoning_effort === "medium") ?? choices[0]).id)
            }} />
          {profile.reasoning_effort !== "default" && <ItemSwitcher label="Reasoning effort" className="h-7"
            disabled={active || pending || model.profiles.length < 2} value={profile.id}
            options={model.profiles.map(p => ({value: p.id, label: p.reasoning_effort}))} onValueChange={setChoice} />}
        </> : active && evo.model_profile ? <span className="muted">{evo.model_profile.split("/").map((part, i) => i === 0 ? agentLabel(part) : part).join(" · ")}</span>
          : !catalog ? <LoadingState label="Checking models" />
          : <Link className="text-xs underline" to="/settings/models">{catalog.error || "Enable models in Settings"}</Link>}
        {promotedSkill && (
          <Link
            to={"/skills/" + encodeURIComponent(promotedSkill.skill_py_path)}
            className="ml-auto inline-flex shrink-0 items-center gap-1 rounded-md bg-secondary/75 px-2 py-1 text-xs font-medium text-foreground transition-colors hover:bg-secondary"
            title="Replay the promoted 0-LLM skill in Skills"
          >
            <span>Verified skill (0 LLM)</span>
            <IconArrowRight size={12} aria-hidden />
          </Link>
        )}
      </div>

      {instruction.trim() && (
        <p
          className="line-clamp-2 border-b pb-2 text-xs leading-relaxed text-muted-foreground"
          title={instruction}
        >
          {instruction}
        </p>
      )}

      {(probes.length > 0 || evo.iterations.length > 0 || pinned) && (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-2xs">
          <div className="ml-auto flex flex-wrap items-center gap-1 tabular-nums">
            {probes.map((probe) => (
              <Button key={`p-${probe.round}`} size="xs" variant="ghost" className="h-5 px-1.5 font-mono text-2xs" asChild>
                <Link to={`?probe=${probe.round}#exploration`}>P{probe.round}</Link>
              </Button>
            ))}
            {evo.iterations.map((item) => (
              <Button key={`r-${item.iter_index}`} size="xs" variant="ghost" className="h-5 px-1.5 font-mono text-2xs" asChild>
                <Link to={`?revision=${item.iter_index}#policy-revisions`}>
                  R{item.iter_index}:{item.execution ? (item.execution.task_passed ? "ok" : "fail") : "draft"}
                </Link>
              </Button>
            ))}
            {pinned && (
              <Button
                size="xs"
                variant="ghost"
                className="h-5 px-1.5 text-2xs"
                onClick={() =>
                  setParams((current) => {
                    current.delete("revision")
                    current.delete("probe")
                    current.delete("evidence")
                    return current
                  })
                }
              >
                Follow
              </Button>
            )}
          </div>
        </div>
      )}
    </section>
  )
}

function ProbeEvidence({ evo }: { evo: Evolution }) {
  const [params] = useSearchParams()
  if (!evo.exploration_findings?.length) return null
  return (
    <div id="exploration" className="space-y-1.5">
      {evo.exploration_findings.map((finding) => {
        const run = evo.executed_runs?.find((snapshot) => snapshot.stage === `01_explore_r${finding.round}`)
        return (
          <details
            className="border-b py-2"
            key={finding.round}
            open={
              params.get("probe") === String(finding.round) ||
              (!params.has("probe") && finding.round === evo.exploration_findings.at(-1)?.round) ||
              undefined
            }
          >
            <summary className="text-xs font-medium tabular-nums">
              Probe {finding.round} · {finding.methods_called.length} calls · {finding.wall_s}s · syntax{" "}
              {finding.ast_compliant ? "ok" : "blocked"}
            </summary>
            <div className="mt-2 space-y-2">
              {finding.error && <p className="text-xs text-destructive">{finding.error}</p>}
              <Tabs defaultValue="measurements">
                <div className="flex flex-wrap items-center gap-1.5">
                  <TabsList className="h-7">
                    {run?.source && (
                      <TabsTrigger value="source" className="text-xs">
                        Python
                      </TabsTrigger>
                    )}
                    <TabsTrigger value="measurements" className="text-xs">
                      Measurements
                    </TabsTrigger>
                    <TabsTrigger value="calls" className="text-xs">
                      Calls
                    </TabsTrigger>
                  </TabsList>
                  <div className="ml-auto flex gap-1">
                    <Button asChild size="xs" variant="ghost">
                      <Link to={"/diagnostics?model=" + finding.llm_call_id}>Model</Link>
                    </Button>
                    {run && (
                      <Button asChild size="xs" variant="ghost">
                        <Link to={"/diagnostics?run=" + run.run_index}>Run #{run.run_index}</Link>
                      </Button>
                    )}
                  </div>
                </div>
                {run?.source && (
                  <TabsContent value="source" className="mt-1.5">
                    <CodeView code={run.source} lang="python" className="max-h-[calc(100dvh-16rem)]" />
                  </TabsContent>
                )}
                <TabsContent value="measurements" className="mt-1.5">
                  <CodeView
                    lang="json"
                    className="max-h-[calc(100dvh-16rem)]"
                    code={JSON.stringify(
                      {
                        result: finding.return_value,
                        robot: finding.post_probe_robot,
                        objects: finding.post_probe_objects,
                      },
                      null,
                      2
                    )}
                  />
                </TabsContent>
                <TabsContent value="calls" className="mt-1.5">
                  <CodeView
                    lang="json"
                    className="max-h-[calc(100dvh-16rem)]"
                    code={JSON.stringify({ calls: finding.methods_called, refusals: finding.limit_refusals }, null, 2)}
                  />
                </TabsContent>
              </Tabs>
            </div>
          </details>
        )
      })}
    </div>
  )
}

function PolicyEditor({ source, taskId, disabled }: { source: string; taskId: string; disabled: boolean }) {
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
            <Button size="xs" disabled={disabled || !policy.trim()}>
              Execute policy
            </Button>
          </AlertDialogTrigger>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>Execute policy?</AlertDialogTitle>
              <AlertDialogDescription>
                Runs AST check and dispatches to the active host ({host?.evidence_source || "unavailable"}).
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Cancel</AlertDialogCancel>
              <AlertDialogAction disabled={disabled} onClick={() => command("evolve/execute", { task_id: taskId, source: policy })}>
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
            {verification.passed_seeds.length}/{verification.seeds.length} seeds passed · {verification.task_id} · p50{" "}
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
  const ast = selected.ast_check as { compliant?: boolean; violations?: string[] } | undefined
  const verify = selected.execution?.verify_result as { passed?: boolean; status?: string; detail?: string } | undefined
  const attr = selected.attribution as { layer?: string; code?: string; summary?: string } | undefined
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
            {selected.execution ? (selected.execution.task_passed ? "Pass" : "Fail") : "Not executed"}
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

      {selected.execution && (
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
          Raw verification &amp; method trace JSON ({selected.execution?.methods?.length ?? 0} calls)
        </summary>
        <CodeView
          lang="json"
          className="mt-1.5 max-h-72"
          code={JSON.stringify(
            {
              syntax: selected.ast_check,
              verifier: selected.execution?.verify_result,
              attribution: selected.attribution,
              methods: selected.execution?.methods,
            },
            null,
            2
          )}
        />
      </details>
    </div>
  )
}

function RevisionEvidence({ evo }: { evo: Evolution }) {
  const { pending, command } = useWorkspace()
  const [params, setParams] = useSearchParams()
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
  const journalCount = selected.journal_entries?.length ?? 0
  return (
    <div ref={section} id="policy-revisions" tabIndex={-1} className="space-y-2">
      <Tabs defaultValue="policy" className="space-y-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <ItemSwitcher value={String(selected.iter_index)} onValueChange={(value) => setParams({ revision: value })}
            label="Revision" className="h-7 w-fit min-w-36 font-mono text-xs"
            options={evo.iterations.map(item => ({ value: String(item.iter_index), label: `Rev ${item.iter_index} · ${item.origin}` }))}
          />
          <span className="tag">
            {selected.execution ? (selected.execution.task_passed ? "Pass" : "Fail") : "Draft"}
          </span>
          {attr?.layer && (
            <span className="tag font-mono">
              {attr.layer}{attr.code ? ` · ${attr.code}` : ""}
            </span>
          )}
          {journalCount > 0 && (
            <span className="inline-flex items-center gap-1 rounded bg-warning/15 px-1.5 py-0.5 font-mono text-2xs text-foreground ring-1 ring-warning/35">
              <IconLock size={10} aria-hidden />
              {journalCount} journaled
            </span>
          )}
          <TabsList className="h-7">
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
          <div className="ml-auto flex flex-wrap gap-1">
            {active ? (
              <>
                <Button
                  size="xs"
                  variant="outline"
                  disabled={disabled}
                  onClick={() => command("evolve/verify_seeds", { task_id: evo.task_id, seeds: [0, 1, 2] })}
                >
                  3-seed gate
                </Button>
                <Button
                  size="xs"
                  variant="outline"
                  disabled={disabled || !selected.execution?.task_passed}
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

        {baseline && (
          <div className="flex flex-wrap items-center gap-2 py-0.5 text-2xs tabular-nums">
            <span className="font-medium">Baseline rev {baseline.iter_index}</span>
            {baseline.task_passed != null && <span className="tag">{baseline.task_passed ? "Pass" : "Fail"}</span>}
            {baseline.evidence_source && <span className="muted">{baseline.evidence_source}</span>}
            {baseline.wall_s != null && <span className="muted font-mono">{baseline.wall_s}s</span>}
            {baseline.call_count != null && <span className="muted font-mono">{baseline.call_count} calls</span>}
            {baselineRevision && (
              <Button
                size="xs"
                variant="ghost"
                className="ml-auto h-5 text-2xs"
                onClick={() => setParams({ revision: String(baselineRevision.iter_index) })}
              >
                Open
              </Button>
            )}
          </div>
        )}

        <TabsContent value="policy" forceMount className="mt-1 data-[state=inactive]:hidden">
          {active ? (
            <PolicyEditor
              key={`${evo.task_id}:${selected.iter_index}:${selected.source}`}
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
        </TabsContent>
      </Tabs>
      <HardeningResults evo={evo} />
    </div>
  )
}

function EventList({ events, compact = false }: { events: Evolution["event_log"]; compact?: boolean }) {
  return (
    <ol className={`${compact ? "max-h-56" : "max-h-[calc(100dvh-16rem)]"} divide-y overflow-auto font-mono text-2xs`}>
      {events
        .slice()
        .reverse()
        .map((event, i) => (
          <li key={i} className="flex flex-wrap items-baseline gap-x-2 py-1">
            <time className="text-muted-foreground tabular-nums">{event.t}</time>
            <strong className="font-sans text-2xs">{event.tag}</strong>
            <span className="wrap-anywhere font-sans text-xs">{event.msg}</span>
          </li>
        ))}
    </ol>
  )
}

function RunEvidence({ evo }: { evo: Evolution }) {
  const { trainingLogs } = useWorkspace()
  const [params] = useSearchParams()
  const probes = evo.exploration_findings ?? []
  const runs = evo.executed_runs ?? []
  const latestRun = runs.at(-1)
  const activeIter = evo.iterations[evo.active_iter_index] ?? evo.iterations.at(-1)
  const hasArtifacts = probes.length > 0 || evo.iterations.length > 0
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
      {/* 1. Exploration probes (appears vertically first once probing starts) */}
      {probes.length > 0 && (
        <details
          className="rounded-lg border bg-card px-3 py-2"
          open={evo.iterations.length === 0 || params.has("probe") || undefined}
        >
          <summary className="flex cursor-pointer items-center justify-between gap-2 text-xs font-semibold text-foreground">
            <span>Exploration probes ({probes.length})</span>
            <span className="font-mono text-2xs font-normal text-muted-foreground tabular-nums">
              {probes.reduce((acc, p) => acc + p.methods_called.length, 0)} MCP calls ·{" "}
              {probes.reduce((acc, p) => acc + (p.limit_refusals?.length ?? 0), 0)} refusals
            </span>
          </summary>
          <div className="mt-1.5">
            <ProbeEvidence evo={evo} />
          </div>
        </details>
      )}

      {/* 2. Compiled / Repaired Policy & Structured Verification + Hardening */}
      {evo.iterations.length > 0 && (
        <div className="rounded-lg border bg-card p-3">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold text-foreground">
              Policy revisions ({evo.iterations.length})
            </h2>
            {evo.kb_branch && (
              <span className="truncate font-mono text-2xs text-muted-foreground" title={evo.kb_branch}>
                {evo.kb_branch}
              </span>
            )}
          </div>
          <RevisionEvidence evo={evo} />
        </div>
      )}

      {/* 3. Closed-loop trace & execution log (bottom vertical section; open when idle/no artifacts yet, collapsible once code is shown) */}
      <details
        className="rounded-lg border bg-card px-3 py-2"
        open={!hasArtifacts || evo.busy || undefined}
      >
        <summary className="flex cursor-pointer items-center justify-between gap-2 text-xs font-medium text-foreground">
          <span className="inline-flex min-w-0 items-center gap-2">
            <span className="status-dot shrink-0" data-busy={evo.busy} data-online={evo.busy || Boolean(latestRun)} aria-hidden />
            <span className="truncate">
              Closed-loop trace <span className="font-normal text-muted-foreground">· {runningScript}</span>
            </span>
          </span>
          <span className="shrink-0 font-mono text-2xs font-normal text-muted-foreground tabular-nums">
            {!hasArtifacts && !evo.busy
              ? "Explore → Compile → Verify → Repair"
              : `${trainingLogs.length} events${runs.length ? ` · ${runs.length} runs` : ""}`}
          </span>
        </summary>
        <div className="mt-2 space-y-2">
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
          {trainingLogs.length ? (
            <EventList events={trainingLogs} compact={hasArtifacts} />
          ) : (
            <EmptyState compact message="Ready to explore or run the selected scenario." />
          )}
        </div>
      </details>
    </section>
  )
}

export function Train() {
  const { evo, evolutionLoading, trainingLogs } = useWorkspace()
  return (
    <>
      <h1 className="sr-only">Train</h1>
      {evo ? (
        <div className="work-stack gap-3">
          <TrainToolbar evo={evo} />
          <RunEvidence evo={evo} />
        </div>
      ) : evolutionLoading ? (
        <LoadingState label="Loading training workspace" />
      ) : trainingLogs.length > 0 ? <EventList events={trainingLogs} /> : null}
    </>
  )
}
