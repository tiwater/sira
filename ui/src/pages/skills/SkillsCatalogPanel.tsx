import { useEffect, useState } from "react"
import { Link, useNavigate, useParams, useSearchParams } from "react-router"
import { IconArrowRight, IconPlayerPlay, IconPlayerStop } from "@tabler/icons-react"
import {
  Gate2StatusBadge,
  PolicySemverBadge,
  SandboxMountedBadge,
} from "../../components/cap-governance-widgets"
import { CodeView, detectCodeLanguage } from "../../components/code-view"
import { EmptyState } from "../../components/empty-state"
import { EvidenceBadge } from "../../components/evidence-badge"
import { IntentJournal } from "../../components/intent-journal"
import { ItemSwitcher } from "../../components/item-switcher"
import { LiveRunMonitor } from "../../components/live-run-monitor"
import { LoadingState } from "../../components/loading-state"
import { Button } from "../../components/ui/button"
import { InfoHoverCard } from "../../components/ui/hover-card"
import { Input } from "../../components/ui/input"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../../components/ui/tabs"
import { prefetchRead, useRead, type Skill } from "../../lib/api"
import { useWorkspace } from "../../workspace"

export function FileContent({
  path,
  revision = 0,
  className = "max-h-[calc(100dvh-7.5rem)]",
}: {
  path: string
  revision?: number
  className?: string
}) {
  const result = useRead<{ content: string }>(
    path ? "kb/file?" + new URLSearchParams({ path }) : null,
    revision,
    0,
    undefined,
    { staleTime: 30_000, keepPrevious: true }
  )
  if (result?.error) return <p role="alert">{result.error}</p>
  if (!path) return <EmptyState message="No file selected." />
  if (!result?.data) return <LoadingState label="Loading file" className={className} />
  if (!result.data.content) return <EmptyState message="This file is empty." />
  const lang = detectCodeLanguage(path, result.data.content)
  return <CodeView code={result.data.content} lang={lang} className={className} />
}

export function SkillsCatalogPanel() {
  const { evo, evolutionLoading, pending, command, wsRoute } = useWorkspace()
  const { id } = useParams()
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()
  const tab = params.get("tab") === "notes" ? "notes" : "source"

  const skills = evo?.available_skills || []
  const selected: Skill | undefined = id ? skills.find((s) => s.skill_py_path === id) : skills[0]
  const scenarios = evo?.scenarios || []
  const leaderboardScenarios = scenarios.filter((s) => s.readonly_leaderboard)
  const defaultTask = selected?.task_id || selected?.skill_name || ""
  const [replayTask, setReplayTask] = useState<string>("")
  const [replaySeed, setReplaySeed] = useState<number | null>(null)

  useEffect(() => {
    if (!selected) return
    const nextTask = selected.task_id || selected.skill_name
    setReplayTask(nextTask)
    const matched = leaderboardScenarios.find((s) => s.task_id === nextTask)
    setReplaySeed(matched?.default_seed ?? null)
  }, [selected?.skill_py_path])

  useEffect(() => {
    if (!selected) return
    if (selected.skill_py_path)
      prefetchRead("kb/file?" + new URLSearchParams({ path: selected.skill_py_path }), undefined, 30_000)
    if (selected.skill_md_path)
      prefetchRead("kb/file?" + new URLSearchParams({ path: selected.skill_md_path }), undefined, 30_000)
  }, [selected?.skill_py_path, selected?.skill_md_path])

  if (!evo) {
    return (
      <>
        <h1 className="sr-only">Skills</h1>
        {evolutionLoading && <LoadingState label="Loading skills" />}
      </>
    )
  }

  if (id && !selected) {
    return (
      <>
        <h1 className="sr-only">Skills</h1>
        <EmptyState message="Skill unavailable for the active host.">
          <Button asChild size="xs" variant="outline">
            <Link to={wsRoute("/skills")}>View skills</Link>
          </Button>
        </EmptyState>
      </>
    )
  }

  if (!skills.length || !selected) {
    return (
      <>
        <h1 className="sr-only">Skills</h1>
        <EmptyState message="No promoted skills for this host.">
          <Button asChild size="xs" variant="outline">
            <Link to={wsRoute("/evolve")}>
              Evolve
              <IconArrowRight size={13} />
            </Link>
          </Button>
        </EmptyState>
      </>
    )
  }

  const replay = evo.step_value_summary.last_skill_replay
  const error = evo.step_value_summary.last_skill_replay_error
  const replayError = error?.skill_py_path === selected.skill_py_path ? error.detail : null
  const supported = ["active", "advisory_sim_prior", "candidate"].includes(selected.status)
  const isRunningThis = Boolean(evo.busy && evo.busy_detail?.includes(selected.skill_py_path))
  const effectiveTask = replayTask || defaultTask
  const matchedScenario = leaderboardScenarios.find((s) => s.task_id === effectiveTask)
  const effectiveSeed = replaySeed ?? matchedScenario?.default_seed ?? 0

  return (
    <>
      <h1 className="sr-only">Skills</h1>
      <section className="work-stack" aria-label={`Skill ${selected.skill_name}`}>
        <Tabs
          className="work-stack"
          value={tab}
          onValueChange={(value) =>
            setParams(
              (previous) => {
                previous.set("tab", value)
                return previous
              },
              { replace: true }
            )
          }
        >
          <div className="flex shrink-0 flex-wrap items-center gap-1.5">
            <ItemSwitcher
              value={selected.skill_py_path}
              onValueChange={(value) => {
                const suffix = tab === "notes" ? "?tab=notes" : ""
                navigate(wsRoute("/skills/" + encodeURIComponent(value)) + suffix)
              }}
              label="Skill"
              className="h-7 min-w-44 flex-1 font-mono text-xs"
              options={skills.map((skill) => ({
                value: skill.skill_py_path,
                label: [
                  skill.skill_name,
                  skill.policy_version || null,
                  skill.status.replaceAll("_", " "),
                ]
                  .filter(Boolean)
                  .join(" · "),
              }))}
            />
            <TabsList variant="line" className="h-7">
              <TabsTrigger value="source" className="text-xs">
                Python
              </TabsTrigger>
              <TabsTrigger value="notes" className="text-xs">
                Notes
              </TabsTrigger>
            </TabsList>
            {leaderboardScenarios.length > 0 && (
              <ItemSwitcher
                value={effectiveTask}
                label="Task scenario"
                disabled={pending || evo.busy}
                className="h-7 max-w-56 font-mono text-xs"
                options={leaderboardScenarios.map((sc) => ({
                  value: sc.task_id,
                  label: sc.task_id,
                  description: sc.name.replaceAll("->", "→"),
                }))}
                onValueChange={(nextTask) => {
                  setReplayTask(nextTask)
                  const sc = leaderboardScenarios.find((s) => s.task_id === nextTask)
                  const nextSeed = sc?.default_seed ?? 0
                  setReplaySeed(nextSeed)
                  void command("execution/reset_task", { task_id: nextTask, seed: nextSeed })
                }}
              />
            )}
            <label className="flex items-center gap-1 text-2xs text-muted-foreground">
              <span>Seed</span>
              <Input
                type="number"
                min={0}
                max={999}
                disabled={pending || evo.busy}
                value={effectiveSeed}
                onChange={(e) => setReplaySeed(Math.max(0, Number(e.target.value) || 0))}
                className="h-7 w-14 px-1.5 font-mono text-xs tabular-nums"
                aria-label="Replay seed"
              />
            </label>
            <Button
              size="xs"
              className="shrink-0"
              disabled={!supported || pending || evo.busy}
              onClick={() =>
                command("kb/run_skill", {
                  skill_py_path: selected.skill_py_path,
                  task_id: effectiveTask,
                  seed: effectiveSeed,
                })
              }
            >
              <IconPlayerPlay size={13} />
              {isRunningThis ? "Replaying…" : "Replay"}
            </Button>
            {evo.busy && (
              <Button
                size="xs"
                variant="destructive"
                disabled={evo.stop_requested}
                onClick={() => command("evolve/abort", { reason: "Operator aborted skill replay" })}
              >
                <IconPlayerStop size={13} />
                Stop
              </Button>
            )}
          </div>

          <div className="mt-1.5 flex shrink-0 flex-wrap items-center gap-1.5 text-xs text-muted-foreground tabular-nums">
            <span className="tag shrink-0">{selected.status.replaceAll("_", " ")}</span>
            <PolicySemverBadge version={selected.policy_version} />
            <Gate2StatusBadge
              stage={selected.promotion_stage || selected.status}
              regression={selected.regression_summary}
              regressedTasks={selected.regressed_tasks}
            />
            <SandboxMountedBadge skillName={selected.skill_name} mounted={selected.mounted_in_sandbox} />
            {selected.evidence_source && <EvidenceBadge source={selected.evidence_source} compact />}
            {Boolean(selected.verified_seeds?.length) && (
              <span className="rounded border bg-muted/45 px-1.5 py-0.5 font-mono text-2xs">
                seeds [{selected.verified_seeds!.join(",")}]
              </span>
            )}
            <InfoHoverCard ariaLabel="Skill verification details" align="start" className="w-80 space-y-1.5">
              <div className="font-mono text-2xs font-semibold text-foreground">{selected.skill_py_path}</div>
              <dl className="grid grid-cols-[auto_1fr] gap-x-2.5 gap-y-1 text-2xs">
                <dt className="text-muted-foreground">Stage</dt>
                <dd className="font-mono text-foreground">{selected.promotion_stage || selected.status}</dd>
                {selected.policy_version && (
                  <>
                    <dt className="text-muted-foreground">Policy tag</dt>
                    <dd className="font-mono text-foreground">{selected.policy_version}</dd>
                  </>
                )}
                {selected.regression_summary && (
                  <>
                    <dt className="text-muted-foreground">Gate-2</dt>
                    <dd className="font-mono text-foreground">
                      {selected.regression_summary.passed}/{selected.regression_summary.total}{" "}
                      {selected.regression_summary.all_passed ? "(passed)" : "(blocked)"}
                    </dd>
                  </>
                )}
                {selected.mcp_tools_sha256 && (
                  <>
                    <dt className="text-muted-foreground">Contract</dt>
                    <dd className="truncate font-mono text-foreground">{selected.mcp_tools_sha256.slice(0, 16)}</dd>
                  </>
                )}
              </dl>
              {selected.verify_detail && (
                <p className="rounded bg-muted/60 px-2 py-1 font-mono text-2xs leading-relaxed text-foreground">
                  {selected.verify_detail}
                </p>
              )}
            </InfoHoverCard>
          </div>

          {(evo.busy || (Boolean(evo.live_steps?.length) && replay?.skill_py_path === selected.skill_py_path)) && (
            <div className="mt-1.5 shrink-0">
              <LiveRunMonitor evo={evo} />
            </div>
          )}

          {!supported && (
            <p role="status" className="muted mt-1 shrink-0">
              Replay unavailable · {selected.status.replaceAll("_", " ")}.
            </p>
          )}

          {replayError !== null && (
            <section role="alert" className="notice notice-error mt-1.5 shrink-0">
              <span className="font-semibold text-destructive">Replay failed: </span>
              <span className="break-words">{replayError}</span>
            </section>
          )}

          {replayError === null && replay?.skill_py_path === selected.skill_py_path && (
            <section className="mt-1.5 shrink-0 border-y py-1.5 text-xs space-y-1 tabular-nums">
              <p className="font-medium">
                Replay:{" "}
                {replay.task_passed ? "Pass" : replay.verify_result?.status === "unverified" ? "Unverified" : "Fail"} ·{" "}
                <span className="font-normal text-muted-foreground">
                  {replay.verify_result?.detail} · {replay.calls} calls · {replay.wall_s}s · seed {replay.seed}
                </span>
              </p>
              {replay.attribution && (
                <p className="muted">
                  {[replay.attribution.layer, replay.attribution.code, replay.attribution.summary]
                    .filter(Boolean)
                    .join(" · ")}
                </p>
              )}
              <details>
                <summary className="text-muted-foreground">Actions ({replay.methods?.length ?? 0})</summary>
                {replay.methods?.length ? (
                  <ol className="ml-5 mt-1 list-decimal space-y-0.5 font-mono text-xs">
                    {replay.methods.map((method, index) => (
                      <li key={index}>{method}</li>
                    ))}
                  </ol>
                ) : (
                  <EmptyState compact message="No actions recorded." />
                )}
              </details>
              {Boolean(replay.journal_entries?.length) && (
                <details>
                  <summary className="text-muted-foreground">Intent journal</summary>
                  <IntentJournal entries={replay.journal_entries} />
                </details>
              )}
            </section>
          )}

          <TabsContent value="source" className="work-stack mt-2">
            <FileContent className="work-source" path={selected.skill_py_path} />
          </TabsContent>
          <TabsContent value="notes" className="work-stack mt-2">
            <FileContent className="work-source" path={selected.skill_md_path} />
          </TabsContent>
        </Tabs>
      </section>
    </>
  )
}
