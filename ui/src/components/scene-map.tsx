import { EmptyState } from "./empty-state"
import { LoadingState } from "./loading-state"
import { IconListDetails } from "@tabler/icons-react"
import { Button } from "./ui/button"
import type { EnvironmentInterferenceState } from "../lib/api"

export interface SceneObject {
  geom_ids?: number[]
  grasped?: boolean
  observable_ambiguous?: boolean
  id?: string
  object_id?: string
  label?: string
  semantic_class?: string
  confidence?: number
  world_m?: unknown
  center_world_m?: unknown
  world?: unknown
  reachable_in_workspace?: boolean
}

export interface LiveObservation {
  observation_id?: string
  scene_observation?: {
    status?: string
    detail?: string
    evidence_source?: string
    snapshot_sha256?: string
    age_ms?: number | null
    clock_id?: string | null
    freshness_status?: string
    observability_status?: string
    resnapshot_required?: boolean
    bound_objects?: Record<string, SceneObject[]>
    raw_snapshot?: {
      objects?: SceneObject[]
      source?: string
      simulator_engine?: string
      render_engine?: string
      l2_pouring_safety?: {
        safe_to_pour?: boolean
        current_radial_offset_m?: number
        safe_radius_m?: number
        cup_tilt_deg?: number
        blocker_reasons?: string[]
      }
    }
  }
  mcp_telemetry?: {
    scene?: { status?: string; step_seq?: number; frame_id?: string; evidence_source?: string; zones?: Record<string, unknown>; occupied_zones?: Record<string, string[]>; objects?: SceneObject[] }
    robot?: {
      robot_model?: string
      base_pos_m?: unknown
      ee_pos_m?: unknown
      gripper_open_ratio?: number
      grasped_object_id?: string | null
      step_seq?: number
      joint_names?: string[]
      joint_pos_rad?: number[]
      joint_limits_rad?: [number, number][]
      workspace_bounds_m?: Record<string, [number, number]>
    }
  } | null
  environment_interference?: EnvironmentInterferenceState | null
  live_runtime?: {
    status?: string
    command_id?: string | null
    steps?: { name?: string; status?: string; detail?: string; latency_ms?: number }[]
    updated_at_ms?: number | null
  } | null
  run_state?: {
    running?: boolean
    label?: string
    elapsed_s?: number
    last_result?: unknown
    error?: string | null
  } | null
}

export type SceneMarker = {
  label: string
  kind: "Zone" | "Object" | "Robot"
  x: number
  y: number
  z?: number
}

export interface ScenePosition {
  x: number
  y: number
}

export function endEffectorPosition(snapshot?: LiveObservation): ScenePosition | undefined {
  const position = snapshot?.mcp_telemetry?.robot?.ee_pos_m
  if (Array.isArray(position) && Number.isFinite(position[0]) && Number.isFinite(position[1])) {
    return { x: position[0], y: position[1] }
  }
}

export function normalizeSceneObjects(raw: unknown): SceneObject[] {
  if (Array.isArray(raw)) {
    return raw.filter((item): item is SceneObject => Boolean(item && typeof item === "object"))
  }
  if (raw && typeof raw === "object") {
    const out: SceneObject[] = []
    for (const [key, val] of Object.entries(raw as Record<string, unknown>)) {
      if (!val || typeof val !== "object") continue
      const rec = val as Record<string, unknown>
      const coords = rec.world_m ?? rec.center_world_m ?? rec.world ?? rec.pos
      out.push({
        ...(rec as SceneObject),
        id: (typeof rec.id === "string" && rec.id) || key,
        object_id: (typeof rec.object_id === "string" && rec.object_id) || key,
        label: (typeof rec.label === "string" && rec.label) || key,
        world_m: Array.isArray(coords) ? (coords as number[]) : undefined,
      })
    }
    return out
  }
  return []
}

export function extractSceneMarkers(snapshot?: LiveObservation): SceneMarker[] {
  const scene = snapshot?.mcp_telemetry?.scene
  const robot = snapshot?.mcp_telemetry?.robot
  const points: SceneMarker[] = []

  function add(label: string, kind: SceneMarker["kind"], position: unknown) {
    if (Array.isArray(position) && Number.isFinite(position[0]) && Number.isFinite(position[1])) {
      points.push({
        label,
        kind,
        x: position[0],
        y: position[1],
        z: Number.isFinite(position[2]) ? position[2] : undefined,
      })
    }
  }

  for (const [label, position] of Object.entries(scene?.zones ?? {})) add(label, "Zone", position)
  const objects = normalizeSceneObjects(scene?.objects ?? snapshot?.scene_observation?.raw_snapshot?.objects)
  for (const object of objects) {
    add(
      object.id || object.object_id || object.label || "Object",
      "Object",
      object.world_m ?? object.center_world_m ?? object.world
    )
  }
  add("Robot base", "Robot", robot?.base_pos_m)
  add("End effector", "Robot", robot?.ee_pos_m)
  return points
}

export function SceneMap({
  snapshot,
  trail,
  onInspectPositions,
}: {
  snapshot?: LiveObservation
  trail: ScenePosition[]
  onInspectPositions?: () => void
}) {
  const points = extractSceneMarkers(snapshot)

  if (!snapshot) {
    return (
      <div className="flex h-full min-h-[16rem] items-center justify-center rounded-lg bg-muted/60 min-[960px]:min-h-0">
        <LoadingState media label="Loading scene positions" />
      </div>
    )
  }
  if (!points.length) {
    return (
      <div className="flex h-full min-h-[16rem] items-center justify-center rounded-lg bg-muted/60 px-4 text-center min-[960px]:min-h-0">
        <EmptyState message="The host has no reported map positions." />
      </div>
    )
  }

  const extent = [...points, ...trail]
  const xs = extent.map((point) => point.x)
  const ys = extent.map((point) => point.y)
  const centerX = (Math.max(...xs) + Math.min(...xs)) / 2
  const centerY = (Math.max(...ys) + Math.min(...ys)) / 2
  const range = Math.max(0.2, Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys))

  return (
    <div className="relative flex h-full min-w-0 flex-1 flex-col min-[960px]:min-h-0">
      <div
        className="relative flex h-72 w-full items-center justify-center overflow-hidden rounded-lg border bg-muted/45 p-2 min-[960px]:h-auto min-[960px]:min-h-0 min-[960px]:flex-1"
        style={{ containerType: "size" }}
      >
        <div
          role="img"
          aria-label="Top-down view of host-reported scene positions"
          className="relative rounded-md border bg-muted"
          style={{ width: "min(100cqw, 100cqh)", height: "min(100cqw, 100cqh)" }}
        >
          <div className="absolute inset-x-0 top-1/2 border-t border-dashed" />
          <div className="absolute inset-y-0 left-1/2 border-l border-dashed" />
          {trail.map((point, index) => (
            <span
              key={index}
              aria-hidden="true"
              data-trail-point
              className="absolute size-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary/45"
              style={{
                left: `${50 + (76 * (point.x - centerX)) / range}%`,
                top: `${50 - (76 * (point.y - centerY)) / range}%`,
              }}
            />
          ))}
          {points.map((point, index) => (
            <div
              key={index}
              title={`${point.kind} · ${point.label} (${point.x.toFixed(3)}, ${point.y.toFixed(3)} m)`}
              className="absolute -translate-x-1/2 -translate-y-1/2 text-center text-2xs hover:z-10"
              style={{
                left: `${50 + (76 * (point.x - centerX)) / range}%`,
                top: `${50 - (76 * (point.y - centerY)) / range}%`,
              }}
            >
              <span
                className={`mx-auto block size-3 rounded-full border border-primary ${
                  point.kind === "Zone" ? "border-dashed bg-background/80" : "bg-primary"
                }`}
              />
              <span className="mt-0.5 inline-block whitespace-nowrap rounded bg-background/90 px-1 py-0 text-2xs shadow-2xs">
                {point.label}
              </span>
            </div>
          ))}
        </div>

        {onInspectPositions && (
          <>
            <span className="pointer-events-none absolute bottom-1.5 left-1.5 z-10 rounded bg-card/85 px-1.5 py-0.5 font-mono text-2xs tabular-nums text-muted-foreground backdrop-blur-xs">
              {points.length} pos{trail.length > 0 ? ` · ${trail.length} trail` : ""}
            </span>
            <Button
              type="button"
              size="xs"
              variant="secondary"
              className="absolute bottom-1.5 right-1.5 z-10 h-6 bg-card/85 px-2 text-xs shadow-xs backdrop-blur-xs"
              onClick={onInspectPositions}
            >
              <IconListDetails size={12} aria-hidden />
              Positions
            </Button>
          </>
        )}
      </div>

      {!onInspectPositions && (
        <div className="mt-1.5 space-y-1.5">
          {Boolean(trail.length) && (
            <p className="muted">End-effector trail · {trail.length} sampled positions</p>
          )}
          <ul aria-label="Reported XY positions" className="flex flex-wrap gap-2">
            {points.map((point, index) => (
              <li key={index} className="tag">
                {point.kind} · {point.label} · {point.x.toFixed(3)}, {point.y.toFixed(3)} m
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
