import { useEffect, useState } from "react"
import {
  IconAlertTriangle,
  IconArrowBackUp,
  IconCheck,
  IconHandStop,
  IconPlayerPlay,
  IconPlayerStop,
  IconRefresh,
  IconSparkles,
  IconTargetArrow,
} from "@tabler/icons-react"
import { EmptyState } from "./components/empty-state"
import { LoadingState } from "./components/loading-state"
import { IntentJournal } from "./components/intent-journal"
import { Button } from "./components/ui/button"
import { ItemSwitcher } from "./components/item-switcher"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs"
import {
  invalidateReadCache,
  request,
  useRead,
  type ExecutionHitlState,
  type HitlCorrectionRecord,
  type SceneObjectItem,
} from "./lib/api"
import { useWorkspace } from "./workspace"

const DISPOSITION_OPTIONS: { value: HitlCorrectionRecord["disposition"]; label: string; hint: string }[] = [
  {
    value: "skill_defect",
    label: "Skill defect → regression test",
    hint: "Policy targeted the wrong object or missed an observable cue; require 0-intervention replay.",
  },
  {
    value: "order_override",
    label: "Order override → this job only",
    hint: "Operator changed preference for this order only; do not alter the general skill.",
  },
  {
    value: "clarification_needed",
    label: "Unobservable distinction → learn to ask",
    hint: "Nothing observable distinguishes the candidates; teach the skill to ask before acting.",
  },
]

function formatCoords(coords?: number[]) {
  if (!Array.isArray(coords) || coords.length < 2) return "—"
  return coords
    .slice(0, 3)
    .map((v) => Number(v).toFixed(3))
    .join(", ")
}

export function Execution() {
  const { hostEpoch, refreshWorkspace } = useWorkspace()
  const [execRev, setExecRev] = useState(0)
  const execRead = useRead<ExecutionHitlState>("execution/state", execRev, 900, hostEpoch, { keepPrevious: true })
  const data = execRead?.data

  const [policyRef, setPolicyRef] = useState("builtin:starter_pick_first")
  const [taskId, setTaskId] = useState("pick_green_and_place_zone")
  const [seed, setSeed] = useState("0")
  const [pauseBeforePick, setPauseBeforePick] = useState(false)
  const [takeoverTab, setTakeoverTab] = useState<"select" | "manual">("select")
  const [disposition, setDisposition] = useState<HitlCorrectionRecord["disposition"]>("skill_defect")
  const [busyAction, setBusyAction] = useState<string | null>(null)
  const [actionAlert, setActionAlert] = useState<string | null>(null)

  useEffect(() => {
    if (!data?.executable_policies?.length) return
    if (!data.executable_policies.some((p) => p.id === policyRef)) {
      setPolicyRef(data.executable_policies[0].id)
    }
  }, [data?.executable_policies, policyRef])

  async function callExec<T = Record<string, unknown>>(subpath: string, payload: object = {}, tag = subpath) {
    setBusyAction(tag)
    setActionAlert(null)
    try {
      const res = await request<T & { ok?: boolean; status?: string; detail?: string }>("execution/" + subpath, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
      if (res && res.ok === false && res.detail) {
        setActionAlert(res.detail)
      }
      invalidateReadCache("execution/state")
      invalidateReadCache("live")
      invalidateReadCache("evolve/state")
      invalidateReadCache("kb/")
      setExecRev((v) => v + 1)
      refreshWorkspace()
      return res
    } catch (err) {
      setActionAlert(String(err))
      return null
    } finally {
      setBusyAction(null)
    }
  }

  if (!data) {
    return (
      <>
        <h1 className="sr-only">Execution</h1>
        {execRead?.error ? <p role="alert" className="notice notice-error">{execRead.error}</p> : <LoadingState label="Loading live execution cockpit" />}
      </>
    )
  }

  const state = data.state
  const isRunning = state === "running_policy" || state === "resuming_policy"
  const inOperatorControl = state === "operator_control"
  const takeoverUnconfirmed = state === "takeover_unconfirmed"
  const canTakeover = state === "running_policy" || state === "failed" || state === "idle"
  const authority = data.host_authority
  const pendingUnknown = authority?.pending_unknown_commands ?? []
  const objects: SceneObjectItem[] = data.scene_objects ?? []
  const selectedObjId = data.selected_target?.object_id ?? null
  const currentHeld = data.grasped_object_id || data.robot_state?.grasped_object_id || authority?.grasped_object_id || null
  const proposal = data.pending_proposal
  const instructionText = data.task_instructions?.[taskId] || data.task_instruction || ""

  const taskOptions = Object.entries(data.task_profiles || {}).map(([id, label]) => ({
    value: id,
    label: label.replaceAll("->", "→"),
  }))

  const authorityBadge = inOperatorControl
    ? { label: "Host-confirmed operator control", tone: "bg-warning/20 text-foreground border-warning/40" }
    : takeoverUnconfirmed
      ? { label: "Takeover unconfirmed — controls locked", tone: "bg-destructive/15 text-destructive border-destructive/40" }
      : isRunning
        ? { label: "Policy executing", tone: "bg-info/15 text-foreground border-info/35" }
        : { label: `Control: ${authority?.control_owner ?? "policy"}`, tone: "bg-muted text-muted-foreground border-border" }

  return (
    <>
      <h1 className="sr-only">Execution & Human-in-the-Loop Intervention</h1>
      <section className="work-stack gap-2.5 overflow-y-auto pr-0.5" aria-label="Live HITL execution controls">
        {/* 1. Top Job & Single `Take over` Action Bar */}
        <section className="shrink-0 space-y-2 rounded-lg border bg-card p-2.5" aria-label="Live job bar">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium ${authorityBadge.tone}`}>
                <span
                  aria-hidden
                  className={`size-1.5 rounded-full ${
                    inOperatorControl ? "bg-warning" : takeoverUnconfirmed ? "bg-destructive" : isRunning ? "bg-info" : "bg-success"
                  }`}
                />
                {authorityBadge.label}
              </span>
              <span className="tag font-mono text-2xs">{data.evidence_source}</span>
              {currentHeld && (
                <span className="rounded-md bg-success/15 px-2 py-0.5 font-mono text-xs font-medium text-foreground">
                  Holding: {currentHeld}
                </span>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              <Button
                type="button"
                size="xs"
                variant={inOperatorControl ? "secondary" : "destructive"}
                disabled={!canTakeover || Boolean(busyAction) || inOperatorControl}
                onClick={() => callExec("takeover", { reason: "Operator clicked Take over in Execution console" }, "takeover")}
              >
                <IconHandStop size={14} />
                {busyAction === "takeover" ? "Requesting stop…" : inOperatorControl ? "Taken over" : "Take over"}
              </Button>
              {(isRunning || inOperatorControl) && (
                <Button
                  type="button"
                  size="xs"
                  variant="outline"
                  disabled={Boolean(busyAction)}
                  onClick={() => callExec("abort", { reason: "Operator stopped live job" }, "abort")}
                >
                  <IconPlayerStop size={13} />
                  Stop
                </Button>
              )}
            </div>
          </div>

          <div className="grid gap-1.5 sm:grid-cols-[minmax(0,1.2fr)_minmax(0,1.2fr)_auto_auto]">
            <ItemSwitcher
              value={policyRef}
              onValueChange={setPolicyRef}
              label="Policy or skill"
              disabled={isRunning || inOperatorControl || Boolean(busyAction)}
              className="h-7 min-w-0 font-mono text-xs"
              options={data.executable_policies.map((p) => ({ value: p.id, label: p.label }))}
            />
            <ItemSwitcher
              value={taskId}
              onValueChange={setTaskId}
              label="Task"
              disabled={isRunning || inOperatorControl || Boolean(busyAction)}
              className="h-7 min-w-0 text-xs"
              options={taskOptions.length ? taskOptions : [{ value: "pick_green_and_place_zone", label: "Pick Green Object → Target Zone A" }]}
            />
            <ItemSwitcher
              value={seed}
              onValueChange={(val) => {
                setSeed(val)
                if (!isRunning && !inOperatorControl) {
                  void callExec("reset_task", { task_id: taskId, seed: Number(val) }, "reset_task")
                }
              }}
              label="Layout seed"
              disabled={isRunning || inOperatorControl || Boolean(busyAction)}
              className="h-7 w-36 font-mono text-xs"
              options={[
                { value: "0", label: "Seed 0 · Standard" },
                { value: "1", label: "Seed 1 · Swapped" },
                { value: "2", label: "Seed 2 · Shifted" },
              ]}
            />
            <div className="flex items-center gap-1">
              <Button
                type="button"
                size="xs"
                variant="outline"
                title="Reset tabletop layout"
                disabled={isRunning || inOperatorControl || Boolean(busyAction)}
                onClick={() => callExec("reset_task", { task_id: taskId, seed: Number(seed) }, "reset_task")}
              >
                <IconRefresh size={13} />
                Reset
              </Button>
              <Button
                type="button"
                size="xs"
                disabled={isRunning || inOperatorControl || Boolean(busyAction)}
                onClick={() =>
                  callExec(
                    "start",
                    {
                      policy_ref: policyRef,
                      task_id: taskId,
                      task_instruction: instructionText,
                      seed: Number(seed),
                      step_delay_ms: 500,
                      pause_before_actuation: pauseBeforePick,
                    },
                    "start"
                  )
                }
              >
                <IconPlayerPlay size={13} />
                {isRunning ? "Running…" : "Run job"}
              </Button>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
            <p className="min-w-0 flex-1 truncate" title={instructionText}>
              {instructionText}
            </p>
            <label className="inline-flex shrink-0 cursor-pointer items-center gap-1.5 select-none">
              <input
                type="checkbox"
                className="rounded border-border"
                checked={pauseBeforePick}
                disabled={isRunning || inOperatorControl}
                onChange={(e) => setPauseBeforePick(e.target.checked)}
              />
              <span>Pause before first motion</span>
            </label>
          </div>
        </section>

        {actionAlert && (
          <section role="alert" className="notice notice-warning flex items-center justify-between gap-2">
            <span className="text-xs">{actionAlert}</span>
            <Button size="xs" variant="ghost" onClick={() => setActionAlert(null)}>
              Dismiss
            </Button>
          </section>
        )}

        {takeoverUnconfirmed && (
          <section role="alert" className="notice notice-error space-y-1">
            <p className="flex items-center gap-1.5 text-xs font-semibold">
              <IconAlertTriangle size={14} />
              Host did not confirm stop and control transfer — operator motion is blocked.
            </p>
            <p className="muted text-xs">
              {authority?.detail || "A local policy pause alone cannot establish that the physical or simulated robot has stopped."}
            </p>
          </section>
        )}

        {/* 2. What the Robot Was Trying to Do */}
        {proposal && (
          <section className="shrink-0 rounded-lg border border-warning/40 bg-warning/5 p-2.5 text-xs space-y-1" aria-label="Paused policy intent">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <span className="font-semibold text-foreground">
                Policy intent before pause · <code className="font-mono">{proposal.subroutine}</code> (step #{proposal.step_index})
              </span>
              {proposal.inferred_target_id && (
                <span className="rounded bg-warning/20 px-1.5 py-0.5 font-mono text-2xs font-medium text-foreground">
                  Proposed target: {proposal.inferred_target_id}
                </span>
              )}
            </div>
            <p className="font-mono text-2xs text-muted-foreground break-all">
              mcp.{proposal.tool}({JSON.stringify(proposal.arguments)})
            </p>
          </section>
        )}

        {/* 3. Dual Operator Takeover Controls (Active once host confirms takeover) */}
        {inOperatorControl && (
          <section className="shrink-0 rounded-lg border-2 border-warning/50 bg-card p-2.5 space-y-2.5" aria-label="Operator takeover controls">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <div>
                <h2 className="text-xs font-semibold">Operator Takeover Active</h2>
                <p className="muted text-2xs">
                  Solve this job once via target selection or manual drive, then return control so TRAX finishes remaining stages and records the correction.
                </p>
              </div>
              {pendingUnknown.length > 0 && (
                <Button
                  size="xs"
                  variant="outline"
                  onClick={() =>
                    callExec(
                      "manual_action",
                      { action: "reconcile_command", params: { command_id: pendingUnknown[0] } },
                      "reconcile"
                    )
                  }
                >
                  Reconcile `{pendingUnknown[0]}`
                </Button>
              )}
            </div>

            <Tabs value={takeoverTab} onValueChange={(v) => setTakeoverTab(v as "select" | "manual")}>
              <TabsList className="h-7">
                <TabsTrigger value="select" className="text-xs">
                  Select target → Pick up
                </TabsTrigger>
                <TabsTrigger value="manual" className="text-xs">
                  Drive manually → Return control
                </TabsTrigger>
              </TabsList>

              <TabsContent value="select" className="mt-2 space-y-2">
                {objects.length === 0 ? (
                  <EmptyState compact message="No tabletop objects observed in current scene." />
                ) : (
                  <div className="grid gap-1.5 sm:grid-cols-3" role="listbox" aria-label="Observed scene objects">
                    {objects.map((obj) => {
                      const oid = obj.id || obj.object_id || "unknown"
                      const coords = obj.world_m || obj.center_world_m
                      const isSelected = selectedObjId === oid
                      return (
                        <button
                          key={oid}
                          type="button"
                          role="option"
                          aria-selected={isSelected}
                          disabled={Boolean(busyAction)}
                          onClick={() => callExec("select_target", { object_id: oid }, `select:${oid}`)}
                          className={`flex flex-col items-start gap-0.5 rounded-md border p-2 text-left text-xs transition-colors ${
                            isSelected
                              ? "border-primary bg-primary/10 ring-1 ring-primary"
                              : "border-border bg-background hover:bg-accent/60"
                          }`}
                        >
                          <span className="flex w-full items-center justify-between gap-1 font-mono font-medium">
                            <span>{oid}</span>
                            {isSelected && <IconCheck size={13} className="text-primary" />}
                          </span>
                          <span className="font-mono text-2xs text-muted-foreground tabular-nums">
                            xyz: [{formatCoords(coords)}]
                          </span>
                          {obj.observable_ambiguous && (
                            <span className="text-2xs text-warning">Observable tie (ambiguous)</span>
                          )}
                        </button>
                      )
                    })}
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 rounded-md bg-muted/60 px-2.5 py-1.5 text-xs">
                  <span className="font-mono text-2xs">
                    {data.selected_target
                      ? `Highlighted: ${data.selected_target.object_id} at [${formatCoords(data.selected_target.world_m)}] (rev #${data.selected_target.step_seq ?? "—"})`
                      : "Click the intended object above to highlight and confirm selection."}
                  </span>
                  <Button
                    type="button"
                    size="xs"
                    disabled={!data.selected_target || Boolean(busyAction)}
                    onClick={() => callExec("pick_selected", { max_drift_m: 0.025 }, "pick_selected")}
                  >
                    <IconTargetArrow size={13} />
                    {busyAction === "pick_selected" ? "Picking…" : "Pick up"}
                  </Button>
                </div>

                {data.verified_hold && currentHeld && (
                  <p role="status" className="flex items-center gap-1.5 text-xs font-medium text-success">
                    <IconCheck size={14} />
                    Verified grasp: robot holds `{currentHeld}` cleanly above tabletop. Ready to return control for placement.
                  </p>
                )}
              </TabsContent>

              <TabsContent value="manual" className="mt-2 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-md bg-muted/50 px-2.5 py-1.5 font-mono text-2xs">
                  <span>EEF (m): [{formatCoords(data.robot_state?.ee_pos_m || authority?.ee_pos_m)}]</span>
                  <span>
                    Gripper:{" "}
                    {typeof data.robot_state?.gripper_open_ratio === "number"
                      ? `${Math.round(data.robot_state.gripper_open_ratio * 100)}% open`
                      : "—"}
                  </span>
                  <span>Held: {currentHeld || "none"}</span>
                </div>

                <div className="flex flex-wrap items-center gap-1">
                  {[
                    { label: "+X 3cm", dx: 0.03, dy: 0, dz: 0 },
                    { label: "-X 3cm", dx: -0.03, dy: 0, dz: 0 },
                    { label: "+Y 3cm", dx: 0, dy: 0.03, dz: 0 },
                    { label: "-Y 3cm", dx: 0, dy: -0.03, dz: 0 },
                    { label: "+Z 4cm", dx: 0, dy: 0, dz: 0.04 },
                    { label: "-Z 4cm", dx: 0, dy: 0, dz: -0.04 },
                  ].map((jog) => (
                    <Button
                      key={jog.label}
                      type="button"
                      size="xs"
                      variant="outline"
                      className="font-mono"
                      disabled={Boolean(busyAction)}
                      onClick={() =>
                        callExec("manual_action", { action: "jog_ee", params: { dx: jog.dx, dy: jog.dy, dz: jog.dz } }, jog.label)
                      }
                    >
                      {jog.label}
                    </Button>
                  ))}
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    disabled={Boolean(busyAction)}
                    onClick={() => callExec("manual_action", { action: "set_gripper", params: { open_ratio: 1.0 } }, "grip_open")}
                  >
                    Open jaw
                  </Button>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    disabled={Boolean(busyAction)}
                    onClick={() => callExec("manual_action", { action: "set_gripper", params: { open_ratio: 0.0 } }, "grip_close")}
                  >
                    Close jaw
                  </Button>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    disabled={Boolean(busyAction)}
                    onClick={() => callExec("manual_action", { action: "go_home", params: {} }, "go_home")}
                  >
                    Go home
                  </Button>
                </div>
              </TabsContent>
            </Tabs>

            {/* Handback & 3-Way Semantic Disposition */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-2">
              <div className="flex min-w-60 flex-1 flex-col gap-0.5">
                <ItemSwitcher
                  value={disposition}
                  onValueChange={(v) => setDisposition(v as HitlCorrectionRecord["disposition"])}
                  label="Correction meaning"
                  className="h-7 text-xs"
                  options={DISPOSITION_OPTIONS.map((d) => ({ value: d.value, label: d.label }))}
                />
                <span className="muted text-2xs">
                  {DISPOSITION_OPTIONS.find((d) => d.value === disposition)?.hint}
                </span>
              </div>
              <Button
                type="button"
                size="xs"
                disabled={Boolean(busyAction)}
                onClick={() =>
                  callExec(
                    "return_control",
                    { disposition },
                    "return_control"
                  )
                }
              >
                <IconArrowBackUp size={14} />
                {busyAction === "return_control" ? "Returning control…" : "Return control & finish job"}
              </Button>
            </div>
          </section>
        )}

        {/* 4. Last Job Outcome Banner */}
        {data.last_result && !inOperatorControl && !isRunning && (
          <section className="shrink-0 rounded-lg border bg-card px-2.5 py-2 text-xs space-y-1" aria-label="Last execution result">
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <span className="font-medium">
                Last job:{" "}
                {data.last_result.task_passed_unassisted
                  ? "Verified unaided (0 interventions)"
                  : data.last_result.task_passed
                    ? `Assisted completion (${data.last_result.human_interventions ?? 1} intervention — skill defect still open)`
                    : `Failed (${data.last_result.status})`}
              </span>
              {typeof data.last_result.wall_s === "number" && (
                <span className="font-mono text-2xs text-muted-foreground">{data.last_result.wall_s}s</span>
              )}
            </div>
            {data.last_result.verify_result?.detail && (
              <p className="muted font-mono text-2xs">{data.last_result.verify_result.detail}</p>
            )}
          </section>
        )}

        {/* 5. Captured HITL Corrections & Auto-Distillation into Unaided 0-LLM Skill */}
        <section className="shrink-0 rounded-lg border bg-card p-2.5 space-y-2" aria-label="Recorded HITL corrections">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <div>
              <h2 className="text-xs font-semibold">
                Recorded Operator Corrections ({data.corrections.length})
              </h2>
              <p className="muted text-2xs">
                Corrections require verified unaided completion (0 interventions) across original, moved/swapped, and control layouts before resolving.
              </p>
            </div>
            <Button
              type="button"
              size="xs"
              disabled={data.unresolved_skill_defects === 0 || data.compiler_busy || isRunning || inOperatorControl || Boolean(busyAction)}
              onClick={() => callExec("compile_correction", { verify_seeds: [0, 1], control_tasks: ["pick_and_place_zone"] }, "compile")}
            >
              <IconSparkles size={13} />
              {data.compiler_busy ? "Compiling & verifying…" : "Compile & verify unaided skill"}
            </Button>
          </div>

          {data.compiler_busy && (
            <div role="status" className="flex items-center gap-1.5 rounded bg-muted/70 px-2 py-1 font-mono text-2xs">
              <span className="status-dot" data-busy="true" aria-hidden />
              <span className="truncate">{data.compiler_busy_detail || "Synthesizing revised 0-LLM skill…"}</span>
            </div>
          )}

          {data.last_hitl_compile_report && (
            <div className="rounded-md border bg-muted/40 p-2 text-xs space-y-1">
              <p className="font-medium">
                Unaided skill verification:{" "}
                {data.last_hitl_compile_report.resolved
                  ? "PASS — Resolved with 0 human interventions & 0 online LLM calls"
                  : "Unresolved — candidate did not pass all unaided checks"}
              </p>
              <ul className="space-y-0.5 font-mono text-2xs text-muted-foreground">
                {(data.last_hitl_compile_report.trials ?? []).map((t, idx) => (
                  <li key={idx}>
                    [{t.passed_unaided ? "PASS" : "FAIL"}] {t.role} · {t.task_id} (seed {t.seed}) · interventions=0 ·{" "}
                    {t.verify_result?.detail || ""}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {data.corrections.length === 0 ? (
            <EmptyState compact message="No operator interventions recorded yet. Run a job and click Take over to capture a correction." />
          ) : (
            <div className="space-y-1.5">
              {data.corrections.slice(0, 6).map((rec) => {
                const propTarget = rec.pre_intervention?.proposed_call?.inferred_target_id || rec.pre_intervention?.proposed_call?.tool || "none"
                const opTarget = rec.intervention?.selected_target_id || rec.intervention?.grasped_object_id || "manual"
                return (
                  <div key={rec.correction_id} className="rounded-md border p-2 text-xs space-y-1">
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span className="font-mono font-medium">
                        {rec.task_id} · proposed `{propTarget}` → operator `{opTarget}`
                      </span>
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-2xs ${
                          rec.resolved ? "bg-success/15 text-foreground" : "bg-warning/20 text-foreground"
                        }`}
                      >
                        {rec.resolved ? "Resolved (0-intervention verified)" : "Unresolved"}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-2 text-2xs text-muted-foreground">
                      <span>
                        Mode: {rec.intervention?.mode} · Disposition: {rec.disposition.replaceAll("_", " ")}
                        {rec.regression_case_id ? ` · Case ${rec.regression_case_id}` : ""}
                      </span>
                      <ItemSwitcher
                        value={rec.disposition}
                        onValueChange={(nextDisp) =>
                          void callExec(
                            "classify_correction",
                            { correction_id: rec.correction_id, disposition: nextDisp },
                            `classify:${rec.correction_id}`
                          )
                        }
                        label="Reclassify"
                        className="h-6 text-2xs"
                        options={DISPOSITION_OPTIONS.map((d) => ({ value: d.value, label: d.label }))}
                      />
                    </div>
                    {rec.clarification_request?.question && (
                      <p className="rounded bg-muted px-2 py-1 font-mono text-2xs">
                        Clarification rule: {rec.clarification_request.question}
                      </p>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </section>

        {/* 6. Live Governed MCP Trace & SQLite Intent Journal */}
        {(data.live_trace.length > 0 || data.journal_entries.length > 0) && (
          <section className="shrink-0 rounded-lg border bg-card p-2.5 text-xs space-y-1.5">
            <details open={isRunning || inOperatorControl}>
              <summary className="cursor-pointer font-medium text-muted-foreground">
                Governed MCP Trace ({data.live_trace.length} calls) & SQLite Intent Journal ({data.journal_entries.length})
              </summary>
              {data.journal_entries.length > 0 && (
                <div className="mt-1.5">
                  <IntentJournal entries={data.journal_entries} />
                </div>
              )}
            </details>
          </section>
        )}
      </section>
    </>
  )
}
