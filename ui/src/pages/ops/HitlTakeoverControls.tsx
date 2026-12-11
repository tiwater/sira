import {
  IconArrowBackUp,
  IconCheck,
  IconHelpCircle,
  IconMapPin,
  IconPlayerPlay,
  IconTargetArrow,
} from "@tabler/icons-react"
import { EmptyState } from "../../components/empty-state"
import { Button } from "../../components/ui/button"
import type { ExecutionHitlState, HostOperatorAction, SceneObjectItem } from "../../lib/api"

export function formatCoords(coords?: number[] | null) {
  if (!Array.isArray(coords) || coords.length < 2) return "—"
  return coords
    .slice(0, 3)
    .map((v) => Number(v).toFixed(3))
    .join(", ")
}

export function HitlClarificationCard({
  pendingClar,
  activeClarRev,
  clarChoice,
  onSelectChoice,
  busyAction,
  rescanRequired,
  callExec,
}: {
  pendingClar: NonNullable<ExecutionHitlState["pending_clarification"]>
  activeClarRev: number
  clarChoice: string
  onSelectChoice: (sel: { requestId: string; candidateRevision: number; option: string }) => void
  busyAction: string | null
  rescanRequired: boolean
  callExec: (subpath: string, payload?: object, tag?: string) => Promise<unknown>
}) {
  return (
    <section className="shrink-0 space-y-3 rounded-lg border bg-card p-3" aria-label="Policy clarification request">
      <div className="space-y-0.5">
        <h2 className="flex items-center gap-1.5 text-xs font-semibold">
          <IconHelpCircle size={15} className="text-info" />
          Operator Confirmation Needed
        </h2>
        <p className="text-xs text-foreground">{pendingClar.question}</p>
        <p className="muted text-2xs">
          Order-intent binding only (<code>authoritative_scene_state=false</code>) — verified against live perception
          before resuming.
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
                onSelectChoice({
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
              {cand.appearance && <span className="text-2xs text-muted-foreground">obs: {cand.appearance}</span>}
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
  )
}

export function HitlTakeoverControls({
  data,
  busyAction,
  rescanRequired,
  orderOnlyOverride,
  onOrderOnlyOverrideChange,
  callExec,
}: {
  data: ExecutionHitlState
  busyAction: string | null
  rescanRequired: boolean
  orderOnlyOverride: boolean
  onOrderOnlyOverrideChange: (val: boolean) => void
  callExec: (subpath: string, payload?: object, tag?: string) => Promise<unknown>
}) {
  const authority = data.host_authority
  const objects: SceneObjectItem[] = data.scene_objects ?? []
  const zoneEntries = Object.entries(data.scene_zones ?? {})
  const occupiedZones = data.scene_occupied_zones ?? {}
  const selectedZoneId = data.selected_zone?.zone_id ?? null
  const currentHeld =
    data.grasped_object_id || data.robot_state?.grasped_object_id || authority?.grasped_object_id || null

  const focusKind =
    data.deduced_operations?.focus?.kind ?? (data.selected_zone ? "zone" : data.selected_target ? "object" : null)
  const focusId =
    data.deduced_operations?.focus?.id ?? data.selected_zone?.zone_id ?? data.selected_target?.object_id ?? null

  const availableActions: HostOperatorAction[] = data.available_actions ?? []
  const globalActions = availableActions.filter((a) => a.target_kind === "none" && a.enabled)
  const focusedAction =
    focusKind && focusId ? availableActions.find((a) => a.target_kind === focusKind && a.target_id === focusId) : undefined

  return (
    <section className="shrink-0 space-y-3 rounded-lg border bg-card p-3" aria-label="Operator takeover controls">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-xs font-semibold">Operator Control</h2>
          <p className="muted text-2xs">Select an observed object or zone to see its available actions.</p>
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
                    {obj.observable_ambiguous && <span className="text-2xs text-warning">Ambiguous appearance</span>}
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
                      <span className="text-2xs text-warning">Blocked by {occupiedZones[zid].join(", ")}</span>
                    ) : null}
                  </button>
                )
              })}
            </div>
          )}
        </div>
      </div>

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

      <details className="rounded-md border px-2.5 py-1.5 text-xs">
        <summary className="cursor-pointer text-2xs font-medium text-muted-foreground hover:text-foreground">
          Manual end-effector jog{rescanRequired ? " (locked until scene re-scan)" : ""}
        </summary>
        <div className="mt-2 space-y-2">
          {rescanRequired && (
            <p className="text-2xs text-warning">Re-scan live scene first before sending manual motion commands.</p>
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
                  callExec(
                    "manual_action",
                    { action: "jog_ee", params: { dx: jog.dx, dy: jog.dy, dz: jog.dz } },
                    jog.label
                  )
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

      <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-2.5">
        <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground select-none">
          <input
            type="checkbox"
            className="rounded border-border"
            checked={orderOnlyOverride}
            onChange={(e) => onOrderOnlyOverrideChange(e.target.checked)}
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
  )
}
