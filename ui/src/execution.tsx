import { useEffect, useState } from "react"
import { Popover } from "radix-ui"
import { Link } from "react-router"
import {
  IconAdjustmentsHorizontal,
  IconAlertTriangle,
  IconArrowBackUp,
  IconCheck,
  IconEyeCheck,
  IconHandStop,
  IconHelpCircle,
  IconMapPin,
  IconPlayerPlay,
  IconPlayerStop,
  IconRefresh,
  IconSparkles,
  IconTargetArrow,
} from "@tabler/icons-react"
import { EmptyState } from "./components/empty-state"
import { LoadingState } from "./components/loading-state"
import { IntentJournal } from "./components/intent-journal"
import { InFlightActionBanner } from "./components/live-run-monitor"
import { describeAction } from "./components/exploration"
import { Button } from "./components/ui/button"
import { ItemSwitcher } from "./components/item-switcher"
import {
  executionReservesHost,
  invalidateReadCache,
  request,
  useRead,
  type ExecutionHitlState,
  type HostOperatorAction,
  type SceneObjectItem,
} from "./lib/api"
import { useWorkspace } from "./workspace"
import { useStoredState } from "./lib/storage"

function formatCoords(coords?: number[] | null) {
  if (!Array.isArray(coords) || coords.length < 2) return "—"
  return coords
    .slice(0, 3)
    .map((v) => Number(v).toFixed(3))
    .join(", ")
}

function lastOutcome(result: NonNullable<ExecutionHitlState["last_result"]>, corrections: ExecutionHitlState["corrections"]) {
  if (result.task_passed == null || result.verify_result?.status === "unverified") return "Task outcome unverified"
  if (!result.task_passed) return `Job failed · ${result.status || "reason not recorded"}`
  if (result.verify_result?.passed === false) return "Task verifier failed"
  if (result.task_passed_unassisted) return result.verify_result?.passed
    ? "Verified unaided (0 interventions)" : "Reported unaided completion"
  if (result.status === "completed_with_clarification") {
    const count = result.clarification_resolutions
    return count === undefined ? "Completed via policy-requested clarification"
      : `Completed via policy-requested clarification (${count} confirmation${count === 1 ? "" : "s"}, 0 forced takeovers)`
  }
  const correction = corrections.find(item => item.correction_id === result.correction_id)
  const count = result.human_interventions
  const detail = count === undefined ? "intervention count unrecorded" : `${count} intervention${count === 1 ? "" : "s"}`
  if (result.status === "completed_with_order_override" || (correction?.disposition ?? result.disposition) === "order_override") {
    return `Completed with job-only override (${detail} — skill unchanged, no open defect)`
  }
  if (correction) return `Assisted completion (${detail} — skill defect ${correction.resolved ? "resolved" : "still open"})`
  return typeof count === "number" && count > 0 ? `Assisted completion (${detail})` : "Task reported complete"
}

export function Execution() {
  const { hostEpoch, refreshWorkspace } = useWorkspace()
  const [execRev, setExecRev] = useState(0)
  const [execFastPoll, setExecFastPoll] = useState(false)
  const execRead = useRead<ExecutionHitlState>("execution/state", execRev, execFastPoll ? 450 : 900, hostEpoch, { keepPrevious: true })
  const data = execRead?.data
  useEffect(() => {
    setExecFastPoll(Boolean(data?.state === "running_policy" || data?.state === "resuming_policy" || data?.in_flight_call))
  }, [data?.state, data?.in_flight_call])

  const [policyRef, setPolicyRef] = useStoredState("sira.exec.policyRef", "builtin:starter_pick_first", (v) => (typeof v === "string" ? v : undefined))
  const [taskId, setTaskId] = useStoredState("sira.exec.taskId", "pick_green_and_place_zone", (v) => (typeof v === "string" ? v : undefined))
  const [seed, setSeed] = useStoredState("sira.exec.seed", "0", (v) => (typeof v === "string" ? v : undefined))
  const [pauseBeforePick, setPauseBeforePick] = useStoredState("sira.exec.pauseBeforePick", false, (v) => (typeof v === "boolean" ? v : undefined))
  const [orderOnlyOverride, setOrderOnlyOverride] = useState(false)
  const [clarSelection, setClarSelection] = useState<{ requestId: string; candidateRevision: number; option: string } | null>(null)
  const [busyAction, setBusyAction] = useState<string | null>(null)
  const [actionAlert, setActionAlert] = useState<string | null>(null)

  useEffect(() => {
    if (!data?.executable_policies?.length) return
    if (!data.executable_policies.some((p) => p.id === policyRef)) {
      setPolicyRef(data.executable_policies[0].id)
    }
  }, [data?.executable_policies, policyRef])

  useEffect(() => {
    if (data?.state === "operator_control") {
      setOrderOnlyOverride(false)
    }
  }, [data?.takeover_id, data?.state])

  async function callExec<T = Record<string, unknown>>(subpath: string, payload: object = {}, tag = subpath, base = "execution") {
    setBusyAction(tag)
    setActionAlert(null)
    try {
      const res = await request<T & { ok?: boolean; status?: string; detail?: string }>(base + "/" + subpath, {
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
        {execRead?.error ? (
          <p role="alert" className="notice notice-error">
            {execRead.error}
          </p>
        ) : (
          <LoadingState label="Loading execution workspace" />
        )}
      </>
    )
  }

  const pending = data.pending_order
  if (pending) {
    return (
      <section className="work-stack" aria-label="Order recovery">
        <h1 className="sr-only">Execution</h1>
        <div className="space-y-2 rounded-lg border bg-card p-3 text-sm">
          <h2 className="font-medium">Order {pending.order_id} is awaiting a host receipt</h2>
          <p className="text-xs text-muted-foreground">Shift {pending.shift_id} · {data.evidence_source}</p>
          <Button size="xs" variant="outline" disabled={Boolean(busyAction)} onClick={async () => {
            const result = await callExec<{ status: string; host_receipt?: { detail?: string } }>(
              "reconcile", { command_id: pending.command_id }, "reconcile", "shift"
            )
            if (result?.status === "reconciliation_required") {
              setActionAlert(result.host_receipt?.detail || "The host has not confirmed the outcome yet.")
            } else if (result?.status === "reconciled") {
              setActionAlert(`Receipt confirmed for order ${pending.order_id}. Shift ${pending.shift_id} can resume.`)
            }
          }}>
            {busyAction ? "Checking…" : "Check host receipt"}
          </Button>
          {actionAlert && <p role="status" className="text-xs">{actionAlert}</p>}
        </div>
      </section>
    )
  }

  const state = data.state
  const isRunning = state === "running_policy" || state === "resuming_policy"
  const isResetting = state === "resetting_task"
  const inOperatorControl = state === "operator_control"
  const awaitingClarification = state === "awaiting_clarification"
  const takeoverUnconfirmed = state === "takeover_unconfirmed"
  const interruptedRestart = state === "interrupted_restart"
  const needsRecovery = takeoverUnconfirmed || interruptedRestart
  const rescanRequired = Boolean(data.rescan_required)
  const transferPending = state === "awaiting_host_takeover" || state === "handback_reconciling"
  const jobEntryLocked = executionReservesHost(data)
  const canTakeover =
    state === "running_policy" ||
    state === "resuming_policy" ||
    state === "awaiting_clarification" ||
    state === "failed" ||
    state === "idle" ||
    state === "aborted" ||
    state === "completed_unassisted" ||
    state === "completed_assisted" ||
    state === "completed_with_clarification"
  const authority = data.host_authority
  // Session state describes the handover workflow. The host owns current control and gripper readings.
  const authorityMatches = authority?.control_owner === "operator" &&
    (authority.takeover_id === undefined || Boolean(data.takeover_id && authority.takeover_id === data.takeover_id))
  const authorityConflict = inOperatorControl && (!authorityMatches || Boolean(execRead?.error))
  const objects: SceneObjectItem[] = data.scene_objects ?? []
  const zoneEntries = Object.entries(data.scene_zones ?? {})
  const occupiedZones = data.scene_occupied_zones ?? {}
  const selectedZoneId = data.selected_zone?.zone_id ?? null
  const currentHeld = data.grasped_object_id || data.robot_state?.grasped_object_id || authority?.grasped_object_id || null
  const proposal = data.pending_proposal
  const pendingClar = data.pending_clarification
  const activeClarRev = pendingClar?.candidate_revision ?? 1
  const clarChoice =
    pendingClar &&
    clarSelection?.requestId === pendingClar.request_id &&
    clarSelection?.candidateRevision === activeClarRev &&
    pendingClar.options.includes(clarSelection.option)
      ? clarSelection.option
      : ""
  const showActiveJob = jobEntryLocked
  const instructionText = showActiveJob ? data.task_instruction : data.task_instructions?.[taskId] || ""

  const focusKind = data.deduced_operations?.focus?.kind ?? (data.selected_zone ? "zone" : data.selected_target ? "object" : null)
  const focusId = data.deduced_operations?.focus?.id ?? data.selected_zone?.zone_id ?? data.selected_target?.object_id ?? null

  const availableActions: HostOperatorAction[] = data.available_actions ?? []
  const globalActions = availableActions.filter((a) => a.target_kind === "none" && a.enabled)
  const focusedAction =
    focusKind && focusId ? availableActions.find((a) => a.target_kind === focusKind && a.target_id === focusId) : undefined

  const taskOptions = Object.entries(data.task_profiles || {}).map(([id, label]) => ({
    value: id,
    label: label.replaceAll("->", "→"),
  }))

  const authorityBadge = inOperatorControl
    ? { label: !authorityConflict ? "Host-confirmed operator control" : "Operator session · authority unconfirmed", dot: "bg-warning", tone: "border-warning/40 bg-warning/15 text-foreground" }
    : awaitingClarification
      ? { label: "Paused — awaiting operator clarification", dot: "bg-info", tone: "border-info/45 bg-info/15 text-foreground" }
      : takeoverUnconfirmed
        ? { label: "Takeover unconfirmed — controls locked", dot: "bg-destructive", tone: "border-destructive/40 bg-destructive/15 text-destructive" }
        : interruptedRestart
          ? { label: "Interrupted restart — verify scene", dot: "bg-warning", tone: "border-warning/45 bg-warning/15 text-foreground" }
          : isRunning
            ? { label: "Policy executing", dot: "bg-info", tone: "border-info/35 bg-info/10 text-foreground" }
            : jobEntryLocked
              ? { label: isResetting ? "Resetting layout" : transferPending ? "Transferring control" : "Waiting for verification", dot: "bg-warning", tone: "border-border bg-muted/60 text-muted-foreground" }
              : { label: state === "idle" ? "Ready" : state.replaceAll("_", " "), dot: "bg-success", tone: "border-border bg-muted/60 text-muted-foreground" }

  const result = data.last_result
  const jobResult = data.job_id && result?.job_id === data.job_id &&
    (!result.policy_sha256 || result.policy_sha256 === data.policy_sha256) &&
    (!result.task_id || result.task_id === data.task_id) ? result : null
  const hasJob = Boolean(data.job_id) || showActiveJob
  const verified = showActiveJob ? null : jobResult?.verify_result
  const taskVerdict = verified?.status === "unverified" || typeof verified?.passed !== "boolean"
    ? (showActiveJob && !needsRecovery ? "Awaiting task verification" : "No bound verifier result")
    : !verified.passed ? "Verifier failed"
    : jobResult?.task_passed === false ? "Verifier passed · job failed"
    : jobResult?.task_passed_unassisted ? "Passed unaided"
    : jobResult?.status === "completed_with_clarification" ? "Passed with clarification"
    : jobResult?.task_passed && jobResult.human_interventions ? "Passed with operator assistance" : "Verifier passed"
  const checkpoint = rescanRequired || needsRecovery ? "Scene confirmation required"
    : data.verified_hold && data.grasped_object_id ? `Confirmed hold · ${data.grasped_object_id}`
    : data.verified_placement && data.placed_zone_id ? `Confirmed placement · ${data.placed_zone_id}`
    : "No confirmed action recorded"

  const hostHeld = authority?.grasped_object_id !== undefined
    ? authority.grasped_object_id : data.robot_state?.grasped_object_id
  return (
    <>
      <section className="work-stack gap-2.5 overflow-y-auto pr-0.5" aria-label="Live execution controls">
        {/* 1. Calm Top Job Toolbar */}
        <section className="shrink-0 space-y-2 rounded-lg border bg-card p-3" aria-label="Live job bar">
          <header className="flex flex-wrap items-center justify-between gap-2">
            <h1 className="text-xl font-semibold tracking-tight">Task execution</h1>
            <a href="#live-context" className="ml-auto text-xs underline min-[960px]:hidden">View scene</a>
            <span className="tag">{data.evidence_source || "Evidence source unknown"}</span>
          </header>
          {hasJob && <section aria-label="Current job evidence" className="space-y-2 border-b pb-3">
            <div><p className="text-xs text-muted-foreground">Job goal</p>
              <p className="break-words font-medium">{data.task_instruction || data.task_id || "Goal not recorded"}</p>
            </div>
            <dl className="grid gap-x-3 gap-y-1 text-xs sm:grid-cols-2">
              <div><dt className="muted">Last confirmed action</dt><dd>{checkpoint}</dd></div>
              <div><dt className="muted">Task outcome</dt><dd>{taskVerdict}</dd></div>
              <div><dt className="muted">Control owner</dt><dd>{authority?.control_owner || "Unknown"}</dd></div>
              <div><dt className="muted">Current gripper</dt><dd>{hostHeld === undefined ? "Not reported" : hostHeld || "Empty"}</dd></div>
              <div><dt className="muted">Host scene revision</dt><dd>{authority?.step_seq != null ? `#${authority.step_seq}` : "Not reported"}</dd></div>
            </dl>
            {proposal && <p className="text-xs">Proposed step {proposal.step_index} · {proposal.subroutine} / {proposal.tool}</p>}
            {isRunning && data.in_flight_call && <InFlightActionBanner call={data.in_flight_call} />}
            {inOperatorControl && !authorityConflict && !rescanRequired && <p className="text-sm font-medium">Check the scene against the job goal before returning control.</p>}
            <details className="text-xs text-muted-foreground">
              <summary className="cursor-pointer">Job identity</summary>
              <p className="break-all">Job · {data.job_id || "Unrecorded"}<br/>Policy · {data.policy_id || "Unrecorded"}<br/>SHA · {data.policy_sha256 || "Unrecorded"}</p>
            </details>
          </section>}
          {!showActiveJob && <div>
            <h2 className="text-sm font-medium">{hasJob ? "Next job" : "Start a job"}</h2>
            {instructionText && <p className="break-words text-xs text-muted-foreground">{instructionText}</p>}
          </div>}
          <div className="flex flex-wrap items-center gap-1.5">
            {!showActiveJob && <>
            <ItemSwitcher
              value={taskId}
              placeholder={taskId}
              onValueChange={setTaskId}
              label="Task"
              disabled={jobEntryLocked || Boolean(busyAction)}
              className="h-7 min-w-44 flex-1 text-xs"
              options={taskOptions.length ? taskOptions : [{ value: "pick_green_and_place_zone", label: "Pick Green Object → Target Zone A" }]}
            />
            <ItemSwitcher
              value={policyRef}
              placeholder={policyRef}
              onValueChange={setPolicyRef}
              label="Policy or skill"
              disabled={jobEntryLocked || Boolean(busyAction)}
              className="h-7 min-w-44 flex-1 font-mono text-xs"
              options={data.executable_policies.map((p) => ({ value: p.id, label: p.label }))}
            />

            </>}
            <div className="flex flex-wrap items-center gap-1">
              {!isRunning && !inOperatorControl && !awaitingClarification && (
                <Button
                  type="button"
                  size="xs"
                  disabled={jobEntryLocked || Boolean(busyAction)}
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
                  Run job
                </Button>
              )}

              {!inOperatorControl && (
                <Button
                  type="button"
                  size="xs"
                  variant={isRunning || awaitingClarification ? "destructive" : "outline"}
                  disabled={!canTakeover || Boolean(busyAction)}
                  onClick={() => callExec("takeover", { reason: "Operator clicked Take over in Execution console" }, "takeover")}
                >
                  <IconHandStop size={14} />
                  {busyAction === "takeover" ? "Stopping…" : "Take over"}
                </Button>
              )}

              {(isRunning || inOperatorControl || awaitingClarification) && (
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

              <Button
                type="button"
                size="icon-xs"
                variant="ghost"
                title="Reset tabletop layout"
                aria-label="Reset tabletop layout"
                disabled={jobEntryLocked || Boolean(busyAction)}
                onClick={() => callExec("reset_task", { task_id: taskId, seed: Number(seed) }, "reset_task")}
              >
                <IconRefresh size={14} />
              </Button>

              <Popover.Root>
                <Popover.Trigger asChild>
                  <Button
                    type="button"
                    size="icon-xs"
                    variant={pauseBeforePick || seed !== "0" ? "secondary" : "ghost"}
                    title="Run options (seed & pre-motion pause)"
                    aria-label="Run options"
                    disabled={jobEntryLocked || Boolean(busyAction)}
                  >
                    <IconAdjustmentsHorizontal size={14} />
                  </Button>
                </Popover.Trigger>
                <Popover.Portal>
                  <Popover.Content
                    align="end"
                    sideOffset={6}
                    collisionPadding={8}
                    className="z-50 w-64 space-y-2.5 rounded-lg border bg-popover p-3 text-xs text-popover-foreground shadow-md"
                  >
                    <div className="space-y-1">
                      <span className="font-medium">Layout seed</span>
                      <ItemSwitcher
                        value={seed}
                        onValueChange={(val) => {
                          setSeed(val)
                          if (!jobEntryLocked) {
                            void callExec("reset_task", { task_id: taskId, seed: Number(val) }, "reset_task")
                          }
                        }}
                        disabled={jobEntryLocked || Boolean(busyAction)}
                        label="Layout seed"
                        className="h-7 w-full font-mono text-xs"
                        options={[
                          { value: "0", label: "Seed 0 · Standard" },
                          { value: "1", label: "Seed 1 · Swapped" },
                          { value: "2", label: "Seed 2 · Shifted" },
                        ]}
                      />
                    </div>
                    <label className="flex cursor-pointer items-center justify-between gap-2 pt-1 select-none">
                      <span>Pause before first motion</span>
                      <input
                        type="checkbox"
                        className="rounded border-border"
                        checked={pauseBeforePick}
                        onChange={(e) => setPauseBeforePick(e.target.checked)}
                      />
                    </label>
                  </Popover.Content>
                </Popover.Portal>
              </Popover.Root>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-2xs font-medium ${authorityBadge.tone}`}>
                <span aria-hidden className={`size-1.5 rounded-full ${authorityBadge.dot}`} />
                {authorityBadge.label}
              </span>
              {proposal?.inferred_target_id && (
                <span className="rounded-md bg-warning/15 px-2 py-0.5 font-mono text-2xs text-foreground">
                  Proposed target: {proposal.inferred_target_id}
                </span>
              )}
              {proposal?.inferred_zone_id && (
                <span className="rounded-md bg-warning/15 px-2 py-0.5 font-mono text-2xs text-foreground">
                  Proposed zone: {proposal.inferred_zone_id}
                </span>
              )}
            </div>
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
          <section role="alert" className="notice notice-error flex flex-wrap items-center justify-between gap-2">
            <div className="space-y-0.5">
              <p className="flex items-center gap-1.5 text-xs font-semibold">
                <IconAlertTriangle size={14} />
                Host did not confirm stop and control transfer — start, reset, and operator motion are locked.
              </p>
              <p className="muted text-xs">
                {authority?.detail || "Verify the robot is physically stopped on the host, then confirm recovery to unlock controls."}
              </p>
            </div>
            <Button
              type="button"
              size="xs"
              variant="outline"
              disabled={Boolean(busyAction)}
              onClick={() => callExec("confirm_recovery", {}, "confirm_recovery")}
            >
              <IconEyeCheck size={13} />
              {busyAction === "confirm_recovery" ? "Checking host & scene…" : "Verify stop & unlock"}
            </Button>
          </section>
        )}

        {interruptedRestart && (
          <section
            role="alert"
            className="shrink-0 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-warning/55 bg-warning/10 px-3 py-2 text-xs"
          >
            <div className="space-y-0.5">
              <p className="flex items-center gap-1.5 font-semibold text-foreground">
                <IconAlertTriangle size={14} className="text-warning" />
                Session interrupted by process restart — scene verification required before starting or resetting.
              </p>
              <p className="muted text-xs">
                {data.last_error || "Inspect the live workcell and confirm recovery to unlock execution controls."}
              </p>
            </div>
            <Button
              type="button"
              size="xs"
              disabled={Boolean(busyAction)}
              onClick={() => callExec("confirm_recovery", {}, "confirm_recovery")}
            >
              <IconEyeCheck size={13} />
              {busyAction === "confirm_recovery" ? "Verifying scene…" : "Verify scene & unlock"}
            </Button>
          </section>
        )}

        {rescanRequired && (
          <section
            role="alert"
            className="shrink-0 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-warning/55 bg-warning/10 px-3 py-2 text-xs"
          >
            <span className="flex items-center gap-1.5 font-medium text-foreground">
              <IconEyeCheck size={15} className="text-warning" />
              Scene changed physically — re-scan live perception before resuming robot motion.
            </span>
            <Button
              type="button"
              size="xs"
              disabled={Boolean(busyAction)}
              onClick={() => callExec("rescan_scene", {}, "rescan_scene")}
            >
              <IconEyeCheck size={13} />
              {busyAction === "rescan_scene" ? "Re-scanning…" : "Re-scan live scene"}
            </Button>
          </section>
        )}

        {/* 2. Policy Question / Physical Exception Pause Card */}
        {awaitingClarification && pendingClar && (
          <section
            className="shrink-0 space-y-3 rounded-lg border bg-card p-3"
            aria-label="Policy clarification request"
          >
            <div className="space-y-0.5">
              <h2 className="flex items-center gap-1.5 text-xs font-semibold">
                <IconHelpCircle size={15} className="text-info" />
                Operator Confirmation Needed
              </h2>
              <p className="text-xs text-foreground">{pendingClar.question}</p>
              <p className="muted text-2xs">
                Order-intent binding only (<code>authoritative_scene_state=false</code>) — verified against live perception before resuming.
              </p>
            </div>

            <div className="grid gap-1.5 sm:grid-cols-3" role="listbox" aria-label="Clarification candidates">
              {(pendingClar.candidate_details?.length
                ? pendingClar.candidate_details
                : pendingClar.options.map((id) => ({ id, kind: "option" as const, world_m: null, appearance: null }))
              ).map((cand) => {
                const isSelected = clarChoice === cand.id
                return (
                  <button
                    key={cand.id}
                    type="button"
                    role="option"
                    aria-selected={isSelected}
                    disabled={Boolean(busyAction)}
                    onClick={() =>
                      setClarSelection({
                        requestId: pendingClar.request_id,
                        candidateRevision: activeClarRev,
                        option: cand.id,
                      })
                    }
                    className={`flex flex-col items-start gap-0.5 rounded-md border p-2.5 text-left text-xs transition-colors ${
                      isSelected
                        ? "border-primary bg-primary/10 ring-1 ring-primary"
                        : "border-border bg-background hover:bg-accent/60"
                    }`}
                  >
                    <span className="flex w-full items-center justify-between gap-1 font-mono font-medium">
                      <span>{cand.id}</span>
                      {isSelected && <IconCheck size={13} className="text-primary" />}
                    </span>
                    {cand.world_m && (
                      <span className="font-mono text-2xs text-muted-foreground tabular-nums">
                        xyz: [{formatCoords(cand.world_m)}]
                      </span>
                    )}
                    {cand.appearance && (
                      <span className="text-2xs text-muted-foreground">obs: {cand.appearance}</span>
                    )}
                  </button>
                )
              })}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-2.5">
              <Button
                type="button"
                size="xs"
                variant="outline"
                disabled={Boolean(busyAction)}
                onClick={() =>
                  callExec(
                    "resolve_clarification",
                    {
                      request_id: pendingClar.request_id,
                      selected_option: "abort_and_escalate",
                      operator_note: "Operator escalated job",
                    },
                    "escalate_clar"
                  )
                }
              >
                Escalate &amp; stop
              </Button>
              <Button
                type="button"
                size="xs"
                disabled={!clarChoice || Boolean(busyAction) || rescanRequired}
                onClick={() =>
                  callExec(
                    "resolve_clarification",
                    {
                      request_id: pendingClar.request_id,
                      candidate_revision: activeClarRev,
                      selected_option: clarChoice,
                      max_drift_m: 0.025,
                    },
                    "resolve_clarification"
                  )
                }
              >
                <IconCheck size={14} />
                {busyAction === "resolve_clarification"
                  ? "Resuming…"
                  : clarChoice
                    ? `Confirm \`${clarChoice}\` & resume`
                    : "Select an option above to confirm"}
              </Button>
            </div>
          </section>
        )}

        {authorityConflict && <section role="alert" className="notice notice-warning space-y-2">
          <h2 className="text-sm font-semibold">Manual control is locked</h2>
          <p className="text-xs">{execRead?.error
            ? "The host state could not be refreshed."
            : "The host has not confirmed this operator session."} Check control ownership on the host, then refresh.</p>
          <Button size="xs" variant="outline" onClick={() => {
            invalidateReadCache("execution/state")
            setExecRev(value => value + 1)
          }}>Refresh host state</Button>
        </section>}

        {/* 3. Calm Operator Takeover Card (Host-Evaluated Readiness + One-Button Resume) */}
        {inOperatorControl && !authorityConflict && (
          <section className="shrink-0 space-y-3 rounded-lg border bg-card p-3" aria-label="Operator takeover controls">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-xs font-semibold">Operator Control</h2>
                <p className="muted text-2xs">
                  Select an observed object or zone to see its available actions.
                </p>
              </div>
              {globalActions.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5">
                  {globalActions.map((act) => (
                    <Button
                      key={act.action_id}
                      type="button"
                      size="xs"
                      variant={act.variant === "primary" ? "default" : act.variant === "ghost" ? "ghost" : "outline"}
                      disabled={Boolean(busyAction)}
                      onClick={() => callExec(act.dispatch.endpoint, act.dispatch.payload, act.action_id)}
                    >
                      {busyAction === act.action_id ? "Working…" : act.label}
                    </Button>
                  ))}
                </div>
              )}
            </div>

            <div className="grid gap-3 lg:grid-cols-2">
              <div className="space-y-1.5">
                <p className="text-2xs font-medium text-muted-foreground">Objects</p>
                {objects.length === 0 ? (
                  <EmptyState compact message="No objects currently visible." />
                ) : (
                  <div className="grid gap-1.5 sm:grid-cols-2" role="listbox" aria-label="Observed scene objects">
                    {objects.map((obj) => {
                      const oid = obj.id || obj.object_id || "unknown"
                      const coords = obj.world_m || obj.center_world_m
                      const isFocused = focusKind === "object" && focusId === oid
                      const isHeld = currentHeld === oid
                      return (
                        <button
                          key={oid}
                          type="button"
                          role="option"
                          aria-selected={isFocused}
                          disabled={Boolean(busyAction)}
                          onClick={() => callExec("select_target", { object_id: oid }, `select:${oid}`)}
                          className={`flex flex-col items-start gap-0.5 rounded-md border p-2 text-left text-xs transition-colors ${
                            isFocused
                              ? "border-primary bg-primary/10 ring-1 ring-primary"
                              : isHeld
                                ? "border-success/50 bg-success/5 hover:bg-accent/60"
                                : "border-border bg-background hover:bg-accent/60"
                          }`}
                        >
                          <span className="flex w-full items-center justify-between gap-1 font-mono font-medium">
                            <span className="flex items-center gap-1">
                              <IconTargetArrow size={12} className="text-muted-foreground" />
                              <span>{oid}</span>
                            </span>
                            {isFocused && <IconCheck size={13} className="text-primary" />}
                          </span>
                          <span className="font-mono text-2xs text-muted-foreground tabular-nums">
                            xyz: [{formatCoords(coords)}]
                          </span>
                          {isHeld && <span className="text-2xs font-medium text-success">Held in gripper</span>}
                          {obj.reachable_in_workspace === false && (
                            <span className="text-2xs text-destructive">Outside reach</span>
                          )}
                          {obj.observable_ambiguous && (
                            <span className="text-2xs text-warning">Ambiguous appearance</span>
                          )}
                        </button>
                      )
                    })}
                  </div>
                )}
              </div>

              <div className="space-y-1.5">
                <p className="text-2xs font-medium text-muted-foreground">Placement Zones</p>
                {zoneEntries.length === 0 ? (
                  <EmptyState compact message="No named zones in current scene." />
                ) : (
                  <div className="grid gap-1.5 sm:grid-cols-2" role="listbox" aria-label="Observed placement zones">
                    {zoneEntries.map(([zid, zcoords]) => {
                      const isFocused = focusKind === "zone" && focusId === zid
                      return (
                        <button
                          key={zid}
                          type="button"
                          role="option"
                          aria-selected={isFocused}
                          disabled={Boolean(busyAction)}
                          onClick={() => callExec("select_zone", { zone_id: zid }, `zone:${zid}`)}
                          className={`flex flex-col items-start gap-0.5 rounded-md border p-2 text-left text-xs transition-colors ${
                            isFocused
                              ? "border-primary bg-primary/10 ring-1 ring-primary"
                              : "border-border bg-background hover:bg-accent/60"
                          }`}
                        >
                          <span className="flex w-full items-center justify-between gap-1 font-mono font-medium">
                            <span className="flex items-center gap-1">
                              <IconMapPin size={12} className="text-muted-foreground" />
                              <span>{zid}</span>
                            </span>
                            {isFocused && <IconCheck size={13} className="text-primary" />}
                          </span>
                          <span className="font-mono text-2xs text-muted-foreground tabular-nums">
                            xyz: [{formatCoords(zcoords)}]
                          </span>
                          {occupiedZones[zid]?.length ? (
                            <span className="text-2xs text-warning">
                              Blocked by {occupiedZones[zid].join(", ")}
                            </span>
                          ) : null}
                        </button>
                      )
                    })}
                  </div>
                )}
              </div>
            </div>

            {/* Host-Evaluated Action Strip for Selected Entity */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-md bg-muted/50 px-3 py-2 text-xs">
              <span className="text-muted-foreground">
                {focusKind === "object" && data.selected_target
                  ? `Highlighted: ${data.selected_target.object_id}${
                      focusedAction && !focusedAction.enabled && focusedAction.blocked_reason
                        ? ` — ${focusedAction.blocked_reason}`
                        : ""
                    }`
                  : focusKind === "zone" && data.selected_zone
                    ? `Highlighted: ${data.selected_zone.zone_id}${
                        focusedAction && !focusedAction.enabled && focusedAction.blocked_reason
                          ? ` — ${focusedAction.blocked_reason}`
                          : ""
                      }`
                    : "Click an object or zone above to act on it."}
              </span>

              {focusedAction?.enabled && (
                <Button
                  type="button"
                  size="xs"
                  disabled={Boolean(busyAction)}
                  onClick={() =>
                    callExec(focusedAction.dispatch.endpoint, focusedAction.dispatch.payload, focusedAction.action_id)
                  }
                >
                  <IconPlayerPlay size={13} />
                  {busyAction === focusedAction.action_id ? "Working…" : focusedAction.label}
                </Button>
              )}
            </div>

            {/* Quiet Fine-Grained Manual Jog Disclosure */}
            <details className="rounded-md border px-2.5 py-1.5 text-xs">
              <summary className="cursor-pointer text-2xs font-medium text-muted-foreground hover:text-foreground">
                Manual end-effector jog{rescanRequired ? " (locked until scene re-scan)" : ""}
              </summary>
              <div className="mt-2 space-y-2">
                {rescanRequired && (
                  <p className="text-2xs text-warning">
                    Re-scan live scene first before sending manual motion commands.
                  </p>
                )}
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-2xs text-muted-foreground">
                  <span>EEF: [{formatCoords(data.robot_state?.ee_pos_m || authority?.ee_pos_m)}] m</span>
                  <span>
                    Jaw:{" "}
                    {typeof data.robot_state?.gripper_open_ratio === "number"
                      ? `${Math.round(data.robot_state.gripper_open_ratio * 100)}% open`
                      : "—"}
                  </span>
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
                      disabled={Boolean(busyAction) || rescanRequired}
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
                    disabled={Boolean(busyAction) || rescanRequired}
                    onClick={() => callExec("manual_action", { action: "set_gripper", params: { open_ratio: 1.0 } }, "grip_open")}
                  >
                    Open jaw
                  </Button>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    disabled={Boolean(busyAction) || rescanRequired}
                    onClick={() => callExec("manual_action", { action: "set_gripper", params: { open_ratio: 0.0 } }, "grip_close")}
                  >
                    Close jaw
                  </Button>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    disabled={Boolean(busyAction) || rescanRequired}
                    onClick={() => callExec("manual_action", { action: "go_home", params: {} }, "go_home")}
                  >
                    Go home
                  </Button>
                </div>
              </div>
            </details>

            {/* Single-Button Handback Footer */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-2.5">
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground select-none">
                <input
                  type="checkbox"
                  className="rounded border-border"
                  checked={orderOnlyOverride}
                  onChange={(e) => setOrderOnlyOverride(e.target.checked)}
                />
                <span>This job only (do not update skill)</span>
              </label>

              <Button
                type="button"
                size="xs"
                disabled={Boolean(busyAction) || rescanRequired}
                onClick={() =>
                  callExec(
                    "return_control",
                    {
                      disposition: orderOnlyOverride ? "order_override" : undefined,
                      resumption_mode: "auto",
                      destination_zone: selectedZoneId || undefined,
                    },
                    "return_control"
                  )
                }
              >
                <IconArrowBackUp size={14} />
                {busyAction === "return_control" ? "Resuming…" : "Return control to policy"}
              </Button>
            </div>
          </section>
        )}

        {/* 4. Compact Outcome & Skill Update Bar */}
        {!inOperatorControl &&
          !isRunning &&
          !awaitingClarification &&
          (data.last_result || data.unresolved_skill_defects > 0 || data.compiler_busy) && (
            <section className="shrink-0 space-y-2 rounded-lg border bg-card p-3 text-xs" aria-label="Last execution result">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="space-y-0.5">
                  {data.last_result && <h2 className="text-xs text-muted-foreground">Last execution result</h2>}
                  {data.last_result ? (
                    <p className="font-medium text-foreground">{lastOutcome(data.last_result, data.corrections)}</p>
                  ) : (
                    <p className="font-medium text-foreground">
                      {data.unresolved_skill_defects} recorded intervention{data.unresolved_skill_defects === 1 ? "" : "s"} awaiting skill update
                    </p>
                  )}
                  {data.last_result?.verify_result?.detail && (
                    <p className="muted font-mono text-2xs">{data.last_result.verify_result.detail}</p>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  {data.corrections.length > 0 && (
                    <Button asChild size="xs" variant="outline">
                      <Link to="/train#interventions">Review in Train ({data.unresolved_skill_defects || data.corrections.length})</Link>
                    </Button>
                  )}
                  {(data.unresolved_skill_defects > 0 || data.compiler_busy) && (
                    <Button
                      type="button"
                      size="xs"
                      disabled={data.unresolved_skill_defects === 0 || data.compiler_busy || Boolean(busyAction)}
                      onClick={() => callExec("compile_correction", { verify_seeds: [0, 1], control_tasks: ["pick_and_place_zone"] }, "compile")}
                    >
                      <IconSparkles size={13} />
                      {data.compiler_busy ? "Compiling & verifying…" : "Compile & verify unaided skill"}
                    </Button>
                  )}
                </div>
              </div>

              {data.compiler_busy && (
                <div role="status" className="flex items-center gap-1.5 rounded bg-muted/70 px-2 py-1 font-mono text-2xs">
                  <span className="status-dot" data-busy="true" aria-hidden />
                  <span className="truncate">{data.compiler_busy_detail || "Synthesizing revised skill…"}</span>
                </div>
              )}

              {data.last_hitl_compile_report && !data.compiler_busy && (
                <p className="rounded bg-muted/50 px-2.5 py-1.5 font-mono text-2xs text-muted-foreground">
                  {data.last_hitl_compile_report.resolved
                    ? "Skill updated and verified unaided (0 interventions)."
                    : data.last_hitl_compile_report.detail || "Candidate revision did not pass all unaided checks — inspect details in Train."}
                </p>
              )}
            </section>
          )}

        {/* 5. Live & Collapsible Trace & Journal */}
        {(data.live_trace.length > 0 || data.journal_entries.length > 0 || Boolean(data.in_flight_call)) && (
          <details open={isRunning || undefined} className="shrink-0 rounded-lg border bg-card px-3 py-2 text-xs">
            <summary className="cursor-pointer font-medium text-muted-foreground hover:text-foreground">
              Activity trace ({data.live_trace.length} calls · {data.journal_entries.length} journal receipts)
            </summary>
            <div className="mt-1.5 divide-y">
              {data.live_trace.map((entry, i) => {
                const { title, outcome } = describeAction(entry)
                return (
                  <div key={i} className="flex items-baseline justify-between gap-2 py-1">
                    <div className="min-w-0 break-words">
                      <span className="font-mono text-2xs text-muted-foreground">#{entry.step}</span>{" "}
                      <span>{title}</span>
                      <span className="block font-mono text-2xs text-muted-foreground">
                        {entry.action}{outcome ? ` → ${outcome}` : ""}
                      </span>
                    </div>
                    <span className="shrink-0 font-mono text-2xs text-muted-foreground tabular-nums">
                      {entry.state}{typeof entry.latency_ms === "number" ? ` · ${Math.round(entry.latency_ms)} ms` : ""}
                    </span>
                  </div>
                )
              })}
            </div>
            {data.journal_entries.length > 0 && (
              <div className="mt-2">
                <IntentJournal entries={data.journal_entries} />
              </div>
            )}
          </details>
        )}
      </section>
    </>
  )
}
