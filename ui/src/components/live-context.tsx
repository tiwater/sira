import { EmptyState } from "./empty-state"
import { LoadingState } from "./loading-state"
import { CodeView } from "./code-view"
import { EvidenceBadge } from "./evidence-badge"
import { Suspense, lazy, useEffect, useRef, useState } from "react"
import { Popover } from "radix-ui"
import {
  IconAdjustmentsHorizontal,
  IconAlertTriangle,
  IconArrowsMaximize,
  IconBolt,
  IconCheck,
  IconCopy,
  IconEraser,
  IconEyeCheck,
  IconLayoutGrid,
  IconLayoutSidebarRight,
  IconRefresh,
  IconRotate,
  IconX,
} from "@tabler/icons-react"
import { Button } from "./ui/button"
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "./ui/dialog"
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "./ui/sheet"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./ui/tabs"
import {
  SceneMap,
  endEffectorPosition,
  extractSceneMarkers,
  normalizeSceneObjects,
  type LiveObservation,
  type ScenePosition,
} from "./scene-map"
import { base, invalidateReadCache, request, useRead, type Host } from "../lib/api"
import { useStoredState } from "../lib/storage"

const SimSceneViewer = lazy(() => import("./sim-scene-viewer"))

function CameraFrame({
  path,
  label,
  interval = 500,
  observationId,
  active = true,
  keepPreviousOnPathChange = false,
  className = "w-full rounded-lg object-cover",
  fallbackClassName = "flex aspect-[4/3] items-center justify-center rounded-lg bg-muted px-2 text-center text-xs text-muted-foreground",
}: {
  path: string
  label: string
  interval?: number
  observationId?: string
  active?: boolean
  keepPreviousOnPathChange?: boolean
  className?: string
  fallbackClassName?: string
}) {
  const [frame, setFrame] = useState("")
  const [failed, setFailed] = useState(false)
  const latestPathRef = useRef(path)
  const intervalRef = useRef(interval)
  const activeRef = useRef(active)
  const triggerRef = useRef<(() => void) | null>(null)
  latestPathRef.current = path
  intervalRef.current = interval
  activeRef.current = active

  const loopKey = keepPreviousOnPathChange ? (observationId ?? "") : `${observationId ?? ""}:${path}`

  useEffect(() => {
    const controller = new AbortController()
    let currentUrl = ""
    let timer: ReturnType<typeof setTimeout> | undefined
    let inFlight = false
    let dirty = true

    async function pump() {
      if (controller.signal.aborted || inFlight || !activeRef.current) return
      inFlight = true
      dirty = false
      clearTimeout(timer)
      timer = undefined
      const reqPath = latestPathRef.current
      try {
        const response = await fetch(base + "api/" + reqPath, { signal: controller.signal, cache: "no-store" })
        if (!response.ok || (observationId && response.headers.get("X-Trax-Observation-Id") !== observationId)) {
          throw new Error("Frame unavailable")
        }
        const blob = await response.blob()
        if (controller.signal.aborted) return
        const nextUrl = URL.createObjectURL(blob)
        const probe = new Image()
        probe.src = nextUrl
        try {
          await probe.decode()
        } catch {}
        if (controller.signal.aborted) {
          URL.revokeObjectURL(nextUrl)
          return
        }
        if (currentUrl) URL.revokeObjectURL(currentUrl)
        currentUrl = nextUrl
        setFrame(nextUrl)
        setFailed(false)
      } catch {
        if (!controller.signal.aborted) setFailed(true)
      } finally {
        inFlight = false
        if (!controller.signal.aborted && activeRef.current) {
          if (dirty || latestPathRef.current !== reqPath) {
            void pump()
          } else {
            timer = setTimeout(() => void pump(), intervalRef.current)
          }
        }
      }
    }

    triggerRef.current = () => {
      if (!activeRef.current) {
        clearTimeout(timer)
        timer = undefined
        return
      }
      dirty = true
      if (!inFlight) {
        clearTimeout(timer)
        timer = undefined
        void pump()
      }
    }

    if (activeRef.current) void pump()
    return () => {
      triggerRef.current = null
      controller.abort()
      clearTimeout(timer)
      if (currentUrl) URL.revokeObjectURL(currentUrl)
      setFrame("")
    }
  }, [loopKey, observationId])

  useEffect(() => {
    triggerRef.current?.()
  }, [active])

  useEffect(() => {
    if (keepPreviousOnPathChange && active) {
      triggerRef.current?.()
    }
  }, [path, keepPreviousOnPathChange, active])

  return failed ? (
    <div role="status" className={fallbackClassName}>
      {label} unavailable
    </div>
  ) : frame ? (
    <img src={frame} alt={label} className={className} draggable={false} />
  ) : (
    <LoadingState media label={`Loading ${label}`} className={fallbackClassName} />
  )
}

const defaultObserver = { azimuth: 60, elevation: -24, distance: 1.25 }
type ObserverCamera = typeof defaultObserver
const observerControls = [
  { key: "azimuth", label: "Orbit", min: -180, max: 180, step: 1, unit: "°" },
  { key: "elevation", label: "Elevation", min: -89, max: 0, step: 1, unit: "°" },
  { key: "distance", label: "Distance", min: 0.25, max: 4, step: 0.05, unit: "m" },
] as const

function wrapAzimuth(deg: number) {
  const wrapped = ((((deg + 180) % 360) + 360) % 360) - 180
  return wrapped === -180 && deg > 0 ? 180 : Math.round(wrapped)
}

function SimulatorObserver({
  observationId,
  active = true,
  camera,
  setCamera,
  showControls,
  setShowControls,
  onSwitchToWebGL,
}: {
  observationId?: string
  active?: boolean
  camera: ObserverCamera
  setCamera: React.Dispatch<React.SetStateAction<ObserverCamera>>
  showControls: boolean
  setShowControls: React.Dispatch<React.SetStateAction<boolean>>
  onSwitchToWebGL?: () => void
}) {
  const viewportRef = useRef<HTMLDivElement>(null)
  const dragRef = useRef<{ x: number; y: number; azimuth: number; elevation: number } | null>(null)
  const query = new URLSearchParams(Object.entries(camera).map(([name, value]) => [name, String(value)]))

  useEffect(() => {
    const el = viewportRef.current
    if (!el) return
    function onWheel(e: WheelEvent) {
      e.preventDefault()
      const delta = e.deltaY > 0 ? 0.08 : -0.08
      setCamera((current) => ({
        ...current,
        distance: Math.round(Math.max(0.25, Math.min(4, current.distance + delta)) * 100) / 100,
      }))
    }
    el.addEventListener("wheel", onWheel, { passive: false })
    return () => el.removeEventListener("wheel", onWheel)
  }, [setCamera])

  return (
    <div
      ref={viewportRef}
      tabIndex={0}
      aria-label="Simulator observer viewport"
      className="relative flex h-72 w-full touch-none cursor-grab items-center justify-center overflow-hidden rounded-lg bg-muted outline-none focus-visible:ring-2 focus-visible:ring-ring active:cursor-grabbing select-none min-[960px]:h-full min-[960px]:min-h-0"
      title="Drag or use arrow keys to orbit · scroll to zoom"
      onKeyDown={(e) => {
        if (e.target !== e.currentTarget) return
        if (e.key === "ArrowLeft") {
          e.preventDefault()
          setCamera((c) => ({ ...c, azimuth: wrapAzimuth(c.azimuth - 5) }))
        } else if (e.key === "ArrowRight") {
          e.preventDefault()
          setCamera((c) => ({ ...c, azimuth: wrapAzimuth(c.azimuth + 5) }))
        } else if (e.key === "ArrowUp") {
          e.preventDefault()
          setCamera((c) => ({ ...c, elevation: Math.min(0, c.elevation + 3) }))
        } else if (e.key === "ArrowDown") {
          e.preventDefault()
          setCamera((c) => ({ ...c, elevation: Math.max(-89, c.elevation - 3) }))
        } else if (e.key === "+" || e.key === "=") {
          e.preventDefault()
          setCamera((c) => ({ ...c, distance: Math.round(Math.max(0.25, c.distance - 0.08) * 100) / 100 }))
        } else if (e.key === "-") {
          e.preventDefault()
          setCamera((c) => ({ ...c, distance: Math.round(Math.min(4, c.distance + 0.08) * 100) / 100 }))
        } else if (e.key === "0") {
          e.preventDefault()
          setCamera(defaultObserver)
        }
      }}
      onPointerDown={(e) => {
        if (e.button !== 0 && e.pointerType === "mouse") return
        dragRef.current = { x: e.clientX, y: e.clientY, azimuth: camera.azimuth, elevation: camera.elevation }
        e.currentTarget.setPointerCapture(e.pointerId)
      }}
      onPointerMove={(e) => {
        if (!dragRef.current) return
        const dx = e.clientX - dragRef.current.x
        const dy = e.clientY - dragRef.current.y
        const azimuth = wrapAzimuth(dragRef.current.azimuth - dx * 0.5)
        const elevation = Math.max(-89, Math.min(0, Math.round(dragRef.current.elevation - dy * 0.35)))
        setCamera((current) =>
          current.azimuth === azimuth && current.elevation === elevation
            ? current
            : { ...current, azimuth, elevation }
        )
      }}
      onPointerUp={(e) => {
        dragRef.current = null
        if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId)
      }}
      onPointerCancel={() => {
        dragRef.current = null
      }}
    >
      <CameraFrame
        path={`sim-view?${query}`}
        label="Simulator observer view"
        interval={450}
        observationId={observationId}
        active={active}
        keepPreviousOnPathChange
        className="h-full w-full object-cover"
        fallbackClassName="flex h-full w-full items-center justify-center bg-muted px-2 text-center text-xs text-muted-foreground"
      />
      {!showControls && (
        <div className="pointer-events-none absolute bottom-1.5 left-1.5 rounded bg-card/80 px-1.5 py-0.5 font-mono text-2xs tabular-nums text-foreground backdrop-blur-xs">
          {camera.azimuth}° · {camera.elevation}° · {camera.distance.toFixed(2)}m
        </div>
      )}
      {showControls && (
        <div
          className="absolute inset-x-2 bottom-2 z-10 rounded-lg border bg-card/95 p-2 shadow-md backdrop-blur-sm"
          onPointerDown={(e) => e.stopPropagation()}
          onWheel={(e) => e.stopPropagation()}
        >
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-foreground">Observer viewpoint (EGL)</span>
            <div className="flex items-center gap-1">
              {onSwitchToWebGL && (
                <Button
                  type="button"
                  size="xs"
                  variant="ghost"
                  className="h-5 px-1.5 text-2xs text-muted-foreground"
                  onClick={onSwitchToWebGL}
                >
                  Use 3D WebGL
                </Button>
              )}
              <Button
                type="button"
                size="icon-xs"
                variant="ghost"
                className="size-5 text-muted-foreground"
                aria-label="Close camera sliders"
                onClick={() => setShowControls(false)}
              >
                <IconX size={12} />
              </Button>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {observerControls.map(({ key, label, min, max, step, unit }) => (
              <label key={key} className="min-w-0 text-xs">
                <span className="flex items-center justify-between gap-1 text-muted-foreground">
                  <span>{label}</span>
                  <output className="font-mono tabular-nums text-foreground">
                    {key === "distance" ? camera[key].toFixed(2) : camera[key]}
                    {unit}
                  </output>
                </span>
                <input
                  type="range"
                  className="mt-0.5 w-full accent-primary"
                  min={min}
                  max={max}
                  step={step}
                  value={camera[key]}
                  aria-label={label}
                  onChange={(event) => setCamera((current) => ({ ...current, [key]: Number(event.target.value) }))}
                />
              </label>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

type DetailsTab = "overview" | "positions" | "raw"

function ObservationDetailsSheet({
  openTab,
  onClose,
  onTabChange,
  host,
  snapshot,
  trailCount,
  onClearTrail,
}: {
  openTab: DetailsTab | null
  onClose: () => void
  onTabChange: (tab: DetailsTab) => void
  host?: Host
  snapshot?: LiveObservation
  trailCount: number
  onClearTrail: () => void
}) {
  const [copied, setCopied] = useState(false)
  const markers = extractSceneMarkers(snapshot)
  const obs = snapshot?.scene_observation
  const robot = snapshot?.mcp_telemetry?.robot
  const boundEntries = Object.entries(obs?.bound_objects ?? {})
  const rawPayload = snapshot
    ? JSON.stringify({ observation: obs, telemetry: snapshot.mcp_telemetry }, null, 2)
    : ""

  const eeCoords =
    Array.isArray(robot?.ee_pos_m) && robot.ee_pos_m.length >= 3 && robot.ee_pos_m.slice(0, 3).every(Number.isFinite)
      ? robot.ee_pos_m
          .slice(0, 3)
          .map((value) => Number(value).toFixed(4))
          .join(", ") + " m"
      : "—"

  const hostFacts: [string, string][] = [
    ["Driver", host?.driver || "—"],
    ["Evidence source", obs?.evidence_source || host?.evidence_source || "—"],
    ["Execution authority", host?.capability_check?.discovered?.execution_authority || "—"],
    ["Perception owner", host?.capability_check?.discovered?.perception_owner || "—"],
    ["Scene status", obs?.status ? obs.status.replaceAll("_", " ") : "—"],
    ["Freshness", obs?.freshness_status ? obs.freshness_status.replaceAll("_", " ") : "—"],
    ["Observability", obs?.observability_status ? obs.observability_status.replaceAll("_", " ") : "—"],
    ["Clock", obs?.clock_id || "—"],
    ["Snapshot age", typeof obs?.age_ms === "number" ? `${obs.age_ms.toFixed(1)} ms` : "—"],
    ["Observation ID", snapshot?.observation_id ? snapshot.observation_id.slice(0, 12) : "—"],
    ...(snapshot?.live_runtime?.status && snapshot.live_runtime.status !== "idle"
      ? ([
          [
            "Host runtime",
            snapshot.live_runtime.command_id
              ? `${snapshot.live_runtime.status} · ${snapshot.live_runtime.command_id}`
              : snapshot.live_runtime.status,
          ],
        ] as [string, string][])
      : []),
  ]

  async function copyRaw() {
    if (!rawPayload) return
    try {
      await navigator.clipboard.writeText(rawPayload)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {}
  }

  return (
    <Sheet open={openTab !== null} onOpenChange={(open) => !open && onClose()}>
      <SheetContent side="right" className="flex w-full flex-col gap-0 p-0 sm:max-w-lg">
        <SheetHeader className="border-b px-4 py-3">
          <div className="flex flex-wrap items-center gap-2 pr-6">
            <SheetTitle className="text-sm">Observation &amp; telemetry details</SheetTitle>
            <EvidenceBadge source={obs?.evidence_source || host?.evidence_source} compact />
          </div>
          <SheetDescription className="text-xs">
            {[host?.driver, obs?.freshness_status?.replaceAll("_", " "), typeof obs?.age_ms === "number" ? `${obs.age_ms.toFixed(1)} ms` : null]
              .filter(Boolean)
              .join(" · ") || "Active host observation"}
          </SheetDescription>
        </SheetHeader>

        <Tabs
          value={openTab ?? "overview"}
          onValueChange={(value) => onTabChange(value as DetailsTab)}
          className="flex min-h-0 flex-1 flex-col gap-0"
        >
          <div className="flex items-center justify-between gap-2 border-b px-4 py-2">
            <TabsList className="h-7">
              <TabsTrigger value="overview" className="text-xs">
                Overview
              </TabsTrigger>
              <TabsTrigger value="positions" className="text-xs">
                Positions{markers.length ? ` (${markers.length})` : ""}
              </TabsTrigger>
              <TabsTrigger value="raw" className="text-xs">
                Raw JSON
              </TabsTrigger>
            </TabsList>
            {openTab === "raw" && rawPayload && (
              <Button type="button" size="xs" variant="outline" onClick={() => void copyRaw()}>
                {copied ? <IconCheck size={13} /> : <IconCopy size={13} />}
                {copied ? "Copied" : "Copy"}
              </Button>
            )}
            {openTab === "positions" && trailCount > 0 && (
              <Button type="button" size="xs" variant="outline" onClick={onClearTrail}>
                <IconEraser size={13} />
                Clear trail ({trailCount})
              </Button>
            )}
          </div>

          <TabsContent value="overview" className="m-0 min-h-0 flex-1 overflow-y-auto p-4 space-y-4">
            {obs?.detail && (
              <p className="rounded-lg bg-muted/60 px-3 py-2 text-xs text-foreground">{obs.detail}</p>
            )}
            <section className="space-y-2">
              <h3 className="section-title">Host & perception</h3>
              <dl className="grid grid-cols-2 gap-x-4 gap-y-2 rounded-lg bg-muted/50 p-3 text-xs">
                {hostFacts.map(([label, value]) => (
                  <div key={label} className="min-w-0">
                    <dt className="text-2xs text-muted-foreground">{label}</dt>
                    <dd className="break-words font-mono text-foreground">{value}</dd>
                  </div>
                ))}
              </dl>
            </section>

            <section className="space-y-2">
              <h3 className="section-title">Robot telemetry</h3>
              <dl className="grid grid-cols-2 gap-x-4 gap-y-2 rounded-lg bg-muted/50 p-3 text-xs tabular-nums">
                <div>
                  <dt className="text-2xs text-muted-foreground">End effector</dt>
                  <dd className="font-mono text-foreground">{eeCoords}</dd>
                </div>
                <div>
                  <dt className="text-2xs text-muted-foreground">Gripper open</dt>
                  <dd className="font-mono text-foreground">
                    {typeof robot?.gripper_open_ratio === "number"
                      ? `${Math.round(robot.gripper_open_ratio * 100)}%`
                      : "—"}
                  </dd>
                </div>
                <div>
                  <dt className="text-2xs text-muted-foreground">Held object</dt>
                  <dd className="font-mono text-foreground">{robot?.grasped_object_id || "None"}</dd>
                </div>
                <div>
                  <dt className="text-2xs text-muted-foreground">Step sequence</dt>
                  <dd className="font-mono text-foreground">
                    {typeof robot?.step_seq === "number" ? robot.step_seq : "—"}
                  </dd>
                </div>
              </dl>
            </section>

            {Array.isArray(robot?.joint_names) &&
              Array.isArray(robot?.joint_pos_rad) &&
              Array.isArray(robot?.joint_limits_rad) &&
              robot.joint_names.length > 0 && (
                <section className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="section-title">Joint limits &amp; margins</h3>
                    {robot.robot_model && <span className="font-mono text-2xs text-muted-foreground">{robot.robot_model}</span>}
                  </div>
                  <div className="space-y-1.5 rounded-lg bg-muted/50 p-3 text-xs tabular-nums">
                    {robot.joint_names.map((name, i) => {
                      const pos = robot.joint_pos_rad?.[i]
                      const lim = robot.joint_limits_rad?.[i]
                      if (typeof pos !== "number" || !Array.isArray(lim) || lim.length < 2) return null
                      const [lo, hi] = lim
                      const span = hi - lo
                      const pct = span > 0 ? Math.max(0, Math.min(100, ((pos - lo) / span) * 100)) : 50
                      const nearLimit = pct <= 10 || pct >= 90
                      return (
                        <div key={name} className="space-y-0.5">
                          <div className="flex items-center justify-between gap-2 font-mono text-2xs">
                            <span className={nearLimit ? "font-medium text-warning" : "text-foreground"}>{name}</span>
                            <span className="text-muted-foreground">
                              <strong className={nearLimit ? "text-warning" : "font-medium text-foreground"}>
                                {pos.toFixed(3)}
                              </strong>{" "}
                              rad <span className="opacity-75">[{lo.toFixed(2)}, {hi.toFixed(2)}]</span>
                            </span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-secondary">
                            <div
                              className={`h-full rounded-full ${nearLimit ? "bg-warning" : "bg-primary"}`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </section>
              )}

            {robot?.workspace_bounds_m && Object.keys(robot.workspace_bounds_m).length > 0 && (
              <section className="space-y-2">
                <h3 className="section-title">Workspace bounds (m)</h3>
                <dl className="grid grid-cols-3 gap-2 rounded-lg bg-muted/50 p-3 font-mono text-2xs tabular-nums">
                  {Object.entries(robot.workspace_bounds_m).map(([axis, bounds]) => (
                    <div key={axis}>
                      <dt className="text-muted-foreground">{axis}</dt>
                      <dd className="text-foreground">
                        {Array.isArray(bounds) && bounds.length >= 2
                          ? `[${Number(bounds[0]).toFixed(2)}, ${Number(bounds[1]).toFixed(2)}]`
                          : "—"}
                      </dd>
                    </div>
                  ))}
                </dl>
              </section>
            )}

            {obs?.raw_snapshot?.l2_pouring_safety && (() => {
              const safety = obs.raw_snapshot.l2_pouring_safety
              const blockers = safety.blocker_reasons ?? []
              return (
                <section className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="section-title">Host safety gate</h3>
                    <span
                      className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-2xs font-medium ${
                        safety.safe_to_pour
                          ? "bg-success/15 text-foreground ring-1 ring-success/30"
                          : "bg-warning/15 text-foreground ring-1 ring-warning/40"
                      }`}
                    >
                      {safety.safe_to_pour ? <IconCheck size={11} aria-hidden /> : <IconAlertTriangle size={11} aria-hidden />}
                      {safety.safe_to_pour ? "Ready" : "Blocked"}
                    </span>
                  </div>
                  <div className="space-y-1 rounded-lg bg-muted/50 p-3 text-xs tabular-nums">
                    <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-2xs text-muted-foreground">
                      {typeof safety.current_radial_offset_m === "number" && (
                        <span>
                          Radial offset{" "}
                          <strong className="text-foreground">
                            {(safety.current_radial_offset_m * 1000).toFixed(1)} mm
                          </strong>
                          {typeof safety.safe_radius_m === "number"
                            ? ` (limit ${(safety.safe_radius_m * 1000).toFixed(0)} mm)`
                            : ""}
                        </span>
                      )}
                      {typeof safety.cup_tilt_deg === "number" && (
                        <span>
                          Tilt <strong className="text-foreground">{safety.cup_tilt_deg.toFixed(1)}°</strong>
                        </span>
                      )}
                    </div>
                    {blockers.length > 0 && (
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        {blockers.map((reason) => (
                          <span key={reason} className="rounded bg-warning/15 px-1.5 py-0.5 font-mono text-2xs text-foreground">
                            {reason.replaceAll("_", " ")}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </section>
              )
            })()}

            {boundEntries.length > 0 && (
              <section className="space-y-2">
                <h3 className="section-title">Bound scene objects</h3>
                <div className="space-y-1.5">
                  {boundEntries.map(([role, items]) =>
                    items.map((item, idx) => {
                      const pos = item.center_world_m ?? item.world_m ?? item.world
                      const coords =
                        Array.isArray(pos) && pos.length >= 3 && pos.slice(0, 3).every(Number.isFinite)
                          ? pos
                              .slice(0, 3)
                              .map((n) => Number(n).toFixed(3))
                              .join(", ") + " m"
                          : null
                      return (
                        <div
                          key={`${role}-${idx}`}
                          className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-muted/50 px-3 py-2 text-xs tabular-nums"
                        >
                          <div className="min-w-0">
                            <span className="font-medium text-foreground">
                              {item.label || item.object_id || item.id || role}
                            </span>
                            <span className="ml-2 font-mono text-2xs text-muted-foreground">
                              {item.object_id || item.id || role}
                            </span>
                          </div>
                          {coords && <span className="font-mono text-2xs text-muted-foreground">{coords}</span>}
                        </div>
                      )
                    })
                  )}
                </div>
              </section>
            )}
          </TabsContent>

          <TabsContent value="positions" className="m-0 min-h-0 flex-1 overflow-y-auto p-4 space-y-3">
            {markers.length > 0 ? (
              <ul aria-label="Reported XY positions" className="divide-y rounded-lg border bg-card">
                {markers.map((point, index) => (
                  <li key={index} className="flex items-center justify-between gap-3 px-3 py-2 text-xs tabular-nums">
                    <div className="flex min-w-0 items-center gap-2">
                      <span className="tag shrink-0">{point.kind}</span>
                      <span className="truncate font-medium text-foreground">{point.label}</span>
                    </div>
                    <span className="shrink-0 font-mono text-2xs text-muted-foreground">
                      {point.x.toFixed(3)}, {point.y.toFixed(3)}
                      {point.z !== undefined ? `, ${point.z.toFixed(3)}` : ""} m
                    </span>
                  </li>
                ))}
              </ul>
            ) : (
              <EmptyState message="The host has no reported map positions." />
            )}
            {trailCount > 0 && (
              <p className="muted">End-effector trail · {trailCount} sampled positions</p>
            )}
          </TabsContent>

          <TabsContent value="raw" className="m-0 flex min-h-0 flex-1 flex-col overflow-hidden p-4">
            {rawPayload ? (
              <CodeView code={rawPayload} lang="json" className="min-h-0 flex-1" />
            ) : (
              <LoadingState label="Loading host state" />
            )}
          </TabsContent>
        </Tabs>
      </SheetContent>
    </Sheet>
  )
}

export function LiveContext({
  host,
  active = true,
  evoBusy = false,
}: {
  host?: Host
  active?: boolean
  evoBusy?: boolean
}) {
  const viewer = useRef<HTMLIFrameElement>(null)
  const [view, setView] = useStoredState("sira.live.view", "", (v) =>
    typeof v === "string" && ["", "simulation", "twin", "map", "state"].includes(v) ? v : undefined
  )
  const [twinMounted, setTwinMounted] = useState(false)
  const [cameraDialog, setCameraDialog] = useState<string | null>(null)
  const [detailsTab, setDetailsTab] = useState<DetailsTab | null>(null)
  const [observerCamera, setObserverCamera] = useStoredState<ObserverCamera>("sira.live.observerCamera", defaultObserver, (raw) => {
    if (!raw || typeof raw !== "object") return undefined
    const r = raw as Record<string, unknown>
    if (typeof r.azimuth === "number" && typeof r.elevation === "number" && typeof r.distance === "number") {
      return { azimuth: r.azimuth, elevation: r.elevation, distance: r.distance }
    }
    return undefined
  })
  const [cameraSyncVersion, setCameraSyncVersion] = useState(0)
  const [resetVersion, setResetVersion] = useState(0)
  const [preferRasterSim, setPreferRasterSim] = useStoredState("sira.live.preferRasterSim", false, (v) =>
    typeof v === "boolean" ? v : undefined
  )
  const [webglFallback, setWebglFallback] = useState(false)
  const [showSimControls, setShowSimControls] = useState(false)
  const cameras = host?.cameras ?? []
  const snapshot = useRead<LiveObservation>("live", 0, evoBusy ? 900 : 3000, undefined, { enabled: active, keepPrevious: true })
  const [track, setTrack] = useState<{ id?: string; points: ScenePosition[] }>({ points: [] })
  const currentSnapshot = snapshot?.data
  const observationId = currentSnapshot?.observation_id
  const matchingHost = !host?.observation_id || host.observation_id === observationId
  const trail = track.id === observationId ? track.points : []

  useEffect(() => {
    setWebglFallback(false)
  }, [observationId, host?.sim_scene_available])

  useEffect(() => {
    const point = endEffectorPosition(currentSnapshot)
    if (!point) return
    setTrack((current) => {
      const points = current.id === observationId ? current.points : []
      const last = points.at(-1)
      return last && last.x === point.x && last.y === point.y
        ? current
        : { id: observationId, points: [...points.slice(-79), point] }
    })
  }, [currentSnapshot, observationId])

  function clearTrail() {
    setTrack({ id: observationId, points: [] })
    viewer.current?.contentWindow?.postMessage({ type: "evidencescene:clearTrail" }, location.origin)
  }

  const simAvailable = Boolean(host?.sim_scene_available || host?.sim_view_available)
  const useWebGLSim = Boolean(host?.sim_scene_available && !preferRasterSim && !webglFallback)
  const selectedView = view === "simulation" && !simAvailable ? "" : view
  const activeView = selectedView || (simAvailable ? "simulation" : "twin")
  useEffect(() => {
    if (host && activeView === "twin") setTwinMounted(true)
  }, [host, activeView])

  const live = matchingHost ? currentSnapshot : undefined
  const obs = live?.scene_observation
  const freshness = obs?.freshness_status
  const obsStatus = obs?.observability_status
  const ageMs = typeof obs?.age_ms === "number" && Number.isFinite(obs.age_ms) ? obs.age_ms : null
  const resnapshotRequired = Boolean(obs?.resnapshot_required)
  const liveRuntime = live?.live_runtime
  const runState = live?.run_state
  const runtimeActive = Boolean(
    (liveRuntime?.status && liveRuntime.status !== "idle") || runState?.running
  )
  const runtimeSummary = runtimeActive
    ? `Host ${liveRuntime?.status && liveRuntime.status !== "idle" ? liveRuntime.status : runState?.label || "running"}${
        liveRuntime?.command_id ? ` · ${liveRuntime.command_id}` : ""
      }`
    : null
  const [staleClockMs, setStaleClockMs] = useState(() => Date.now())
  useEffect(() => {
    if (!snapshot?.error) return
    const timer = setInterval(() => setStaleClockMs(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [snapshot?.error])
  const pollStaleSec =
    snapshot?.error && snapshot.fetchedAt
      ? Math.max(1, Math.round((staleClockMs - snapshot.fetchedAt) / 1000))
      : null
  const perceptionTone: "error" | "warning" | "ok" =
    snapshot?.error || resnapshotRequired || (freshness && freshness !== "fresh")
      ? resnapshotRequired
        ? "error"
        : "warning"
      : obsStatus && obsStatus !== "ok" && obsStatus !== "verified"
        ? "warning"
        : "ok"
  const perceptionLabel = snapshot?.error
    ? `Cached${pollStaleSec ? ` · ${pollStaleSec}s` : ""}`
    : resnapshotRequired
      ? "Resnapshot req"
      : freshness
        ? `${freshness.replaceAll("_", " ")}${ageMs != null ? ` · ${ageMs < 10 ? ageMs.toFixed(1) : Math.round(ageMs)}ms` : ""}`
        : null
  const perceptionTitle = [
    runtimeSummary,
    freshness ? `Freshness: ${freshness.replaceAll("_", " ")}` : null,
    ageMs != null ? `Snapshot age: ${ageMs.toFixed(1)} ms` : null,
    obsStatus ? `Observability: ${obsStatus.replaceAll("_", " ")}` : null,
    resnapshotRequired ? "Resnapshot required before actuation" : null,
    snapshot?.error ? `Poll degraded: ${snapshot.error}` : null,
  ]
    .filter(Boolean)
    .join(" · ")

  const activeDialogCam =
    cameraDialog === "all"
      ? "all"
      : cameraDialog && cameras.includes(cameraDialog)
        ? cameraDialog
        : null

  const previewCameras = cameras.slice(0, 4)
  const hiddenCameraCount = Math.max(0, cameras.length - previewCameras.length)

  const envInterf = live?.environment_interference ?? null
  const mcpScene = live?.mcp_telemetry?.scene
  const occupiedZones = mcpScene?.occupied_zones ?? {}
  const zoneNames = Object.keys(mcpScene?.zones ?? {})
  const defaultZone = zoneNames.includes("station_pad") ? "station_pad" : zoneNames[0] || "target_zone_a"
  const sceneObjects = normalizeSceneObjects(mcpScene?.objects)
  const unreachableObj = sceneObjects.find((o) => o.reachable_in_workspace === false)
  const outOfReachObj = unreachableObj?.id || unreachableObj?.object_id || null
  const hasActiveDisturbance = Boolean(
    envInterf &&
      (envInterf.sensor_noise_active ||
        envInterf.domain_randomization_active ||
        envInterf.armed_bump_on_approach ||
        (envInterf.armed_slip_on_transit && envInterf.armed_slip_on_transit !== "none") ||
        envInterf.camera_occlusion_active ||
        Object.keys(occupiedZones).length > 0)
  )
  const [simBusy, setSimBusy] = useState<string | null>(null)
  const [simFeedback, setSimFeedback] = useState<string | null>(null)
  async function runSimAction(subpath: "interference" | "rescan_scene", payload: object, tag: string) {
    setSimBusy(tag)
    setSimFeedback(null)
    try {
      const res = await request<{ ok?: boolean; status?: string; detail?: string; error?: string }>("execution/" + subpath, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })
      if (res && (res.ok === false || res.status === "busy" || res.status === "unavailable" || Boolean(res.error))) {
        setSimFeedback(res.detail || res.error || `Simulator action declined (${res.status || "rejected"}).`)
      }
      invalidateReadCache("live")
      invalidateReadCache("execution/state")
    } catch (err) {
      setSimFeedback(err instanceof Error ? err.message : String(err))
    } finally {
      setSimBusy(null)
    }
  }

  return (
    <section
      className="flex min-w-0 flex-col gap-1.5 min-[960px]:h-full min-[960px]:overflow-hidden"
      aria-label="Live robot observation"
    >
      <Tabs
        value={activeView}
        onValueChange={setView}
        className="relative flex min-w-0 flex-col gap-0 min-[960px]:min-h-0 min-[960px]:flex-1"
      >
        <div
          className="pointer-events-none absolute inset-x-2 top-2 z-20 flex items-center justify-between gap-1.5"
          onPointerDown={(e) => e.stopPropagation()}
        >
          <TabsList className="pointer-events-auto h-7 border border-border/70 bg-card/85 p-0.5 shadow-xs backdrop-blur-md">
            {simAvailable && (
              <TabsTrigger
                value="simulation"
                className="h-6 px-2 text-xs"
                title="MuJoCo simulator physics ground truth (3D WebGL)"
              >
                Sim
              </TabsTrigger>
            )}
            <TabsTrigger
              value="twin"
              className="h-6 px-2 text-xs"
              title="EvidenceScene perception-owner 3D spatial reconstruction"
            >
              Twin
            </TabsTrigger>
            <TabsTrigger
              value="map"
              className="h-6 px-2 text-xs"
              title="2D XY scene footprint & end-effector trajectory"
            >
              Map
            </TabsTrigger>
            <TabsTrigger
              value="state"
              className="h-6 px-2 text-xs"
              title="Committed host observation & MCP telemetry"
            >
              State
            </TabsTrigger>
          </TabsList>

          <div
            className={
              "pointer-events-auto flex items-center gap-0.5 rounded-lg border border-border/70 bg-card/85 p-0.5 shadow-xs backdrop-blur-md " +
              (activeView === "twin" ? "mr-10" : "")
            }
          >
            {runtimeActive && !perceptionLabel && (
              <button
                type="button"
                onClick={() => setDetailsTab("overview")}
                title={runtimeSummary || "Host running"}
                aria-label={runtimeSummary || "Host running"}
                className="inline-flex items-center px-1.5 py-1"
              >
                <span className="status-dot shrink-0" data-busy={true} aria-hidden />
              </button>
            )}
            {perceptionLabel && (
              <button
                type="button"
                onClick={() => setDetailsTab("overview")}
                title={perceptionTitle || "Inspect perception health"}
                className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-2xs font-medium tabular-nums transition-colors hover:bg-accent/70 ${
                  perceptionTone === "error"
                    ? "bg-destructive/15 text-destructive"
                    : perceptionTone === "warning"
                      ? "bg-warning/15 text-foreground"
                      : "text-muted-foreground"
                }`}
              >
                {runtimeActive ? (
                  <span className="status-dot shrink-0" data-busy={true} aria-hidden />
                ) : (
                  <span
                    aria-hidden
                    className={`size-1.5 shrink-0 rounded-full ${
                      perceptionTone === "error"
                        ? "bg-destructive"
                        : perceptionTone === "warning"
                          ? "bg-warning"
                          : "bg-success"
                    }`}
                  />
                )}
                <span>{perceptionLabel}</span>
              </button>
            )}
            {simAvailable && envInterf && host?.evidence_source !== "physical_robot" && (
              <Popover.Root>
                <Popover.Trigger asChild>
                  <Button
                    type="button"
                    size="icon-xs"
                    variant={hasActiveDisturbance ? "secondary" : "ghost"}
                    title="Simulator disturbances & tabletop actions"
                    aria-label="Simulator disturbances"
                    className="relative"
                  >
                    <IconBolt size={13} />
                    {hasActiveDisturbance && (
                      <span aria-hidden className="absolute right-0.5 top-0.5 size-1.5 rounded-full bg-warning" />
                    )}
                  </Button>
                </Popover.Trigger>
                <Popover.Portal>
                  <Popover.Content
                    align="end"
                    sideOffset={8}
                    collisionPadding={8}
                    className="z-50 w-80 max-w-[calc(100vw-1rem)] space-y-2.5 rounded-lg border bg-popover p-3 text-xs text-popover-foreground shadow-md"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-foreground">Simulator Environment</span>
                      <button
                        type="button"
                        disabled={Boolean(simBusy)}
                        onClick={() => void runSimAction("interference", { kind: "reset_disturbances", params: {} }, "reset")}
                        className="text-2xs text-muted-foreground underline hover:text-foreground disabled:opacity-50"
                      >
                        Reset clean
                      </button>
                    </div>

                    {simFeedback && (
                      <div
                        role="alert"
                        className="flex items-start justify-between gap-2 rounded-md border border-warning/50 bg-warning/10 px-2.5 py-1.5 text-2xs text-foreground"
                      >
                        <span className="min-w-0 flex-1 break-words">{simFeedback}</span>
                        <button
                          type="button"
                          onClick={() => setSimFeedback(null)}
                          className="shrink-0 text-muted-foreground underline hover:text-foreground"
                        >
                          Dismiss
                        </button>
                      </div>
                    )}

                    <label className="flex cursor-pointer items-center justify-between gap-2 rounded-md border bg-muted/40 px-2.5 py-1.5">
                      <span>Sensor noise &amp; servo backlash</span>
                      <input
                        type="checkbox"
                        className="rounded border-border"
                        disabled={Boolean(simBusy)}
                        checked={Boolean(envInterf.sensor_noise_active)}
                        onChange={() =>
                          void runSimAction(
                            "interference",
                            {
                              kind: "configure_environment",
                              params: {
                                sensor_noise: !envInterf.sensor_noise_active,
                                domain_randomization: !envInterf.domain_randomization_active,
                              },
                            },
                            "noise"
                          )
                        }
                      />
                    </label>

                    <div className="space-y-1">
                      <p className="text-2xs text-muted-foreground">Inject disturbance</p>
                      <div className="flex flex-wrap gap-1">
                        <Button
                          type="button"
                          size="xs"
                          variant={envInterf.armed_bump_on_approach ? "secondary" : "outline"}
                          disabled={Boolean(simBusy)}
                          onClick={() =>
                            void runSimAction(
                              "interference",
                              { kind: "configure_environment", params: { arm_bump_on_approach: true } },
                              "bump"
                            )
                          }
                        >
                          Bump on approach
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant={envInterf.armed_slip_on_transit === "in_workspace" ? "secondary" : "outline"}
                          disabled={Boolean(simBusy)}
                          onClick={() =>
                            void runSimAction(
                              "interference",
                              { kind: "configure_environment", params: { arm_slip_on_transit: "in_workspace" } },
                              "slip_in"
                            )
                          }
                        >
                          Slip (in reach)
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant={envInterf.armed_slip_on_transit === "out_of_reach" ? "secondary" : "outline"}
                          disabled={Boolean(simBusy)}
                          onClick={() =>
                            void runSimAction(
                              "interference",
                              { kind: "configure_environment", params: { arm_slip_on_transit: "out_of_reach" } },
                              "slip_out"
                            )
                          }
                        >
                          Slip (out of reach)
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant={Object.keys(occupiedZones).length > 0 ? "secondary" : "outline"}
                          disabled={Boolean(simBusy)}
                          onClick={() =>
                            void runSimAction("interference", { kind: "obstruct_zone", params: { zone_id: defaultZone } }, "obstruct")
                          }
                        >
                          Block zone
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant={envInterf.camera_occlusion_active ? "secondary" : "outline"}
                          disabled={Boolean(simBusy)}
                          onClick={() =>
                            void runSimAction(
                              "interference",
                              { kind: "occlude_camera", params: { mode: "persistent", clear_on_home: false } },
                              "occlude"
                            )
                          }
                        >
                          Occlude camera
                        </Button>
                      </div>
                    </div>

                    <div className="space-y-1 border-t pt-2">
                      <p className="text-2xs text-muted-foreground">Simulated human tabletop hands</p>
                      <div className="flex flex-wrap gap-1">
                        <Button
                          type="button"
                          size="xs"
                          variant="outline"
                          disabled={Boolean(simBusy)}
                          onClick={() =>
                            void runSimAction(
                              "interference",
                              { kind: "human_clear_zone", params: { zone_id: Object.keys(occupiedZones)[0] || defaultZone } },
                              "clear_zone"
                            )
                          }
                        >
                          Clear zone
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant="outline"
                          disabled={Boolean(simBusy)}
                          onClick={() =>
                            void runSimAction(
                              "interference",
                              { kind: "human_move_object_into_workspace", params: outOfReachObj ? { object_id: outOfReachObj } : {} },
                              "move_in"
                            )
                          }
                        >
                          Move into reach
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant="outline"
                          disabled={Boolean(simBusy)}
                          onClick={() => void runSimAction("interference", { kind: "human_clear_occlusion", params: {} }, "clear_cam")}
                        >
                          Clear camera
                        </Button>
                        <Button
                          type="button"
                          size="xs"
                          variant="outline"
                          disabled={Boolean(simBusy)}
                          onClick={() => void runSimAction("rescan_scene", {}, "rescan")}
                        >
                          <IconEyeCheck size={12} />
                          Re-scan
                        </Button>
                      </div>
                    </div>
                  </Popover.Content>
                </Popover.Portal>
              </Popover.Root>
            )}
            {activeView === "simulation" && matchingHost && (
              <>
                <Button
                  type="button"
                  size="icon-xs"
                  variant={showSimControls ? "default" : "ghost"}
                  title="Camera sliders"
                  aria-label="Toggle camera sliders"
                  aria-expanded={showSimControls}
                  onClick={() => setShowSimControls((v) => !v)}
                >
                  <IconAdjustmentsHorizontal size={13} />
                </Button>
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  title="Reset viewpoint"
                  aria-label="Reset viewpoint"
                  onClick={() => {
                    setObserverCamera(defaultObserver)
                    setCameraSyncVersion((v) => v + 1)
                    setResetVersion((v) => v + 1)
                  }}
                >
                  <IconRotate size={13} />
                </Button>
              </>
            )}
            {activeView === "twin" && (
              <>
                <Button size="icon-xs" variant="ghost" title="Clear trajectory" aria-label="Clear trajectory" onClick={clearTrail}>
                  <IconEraser size={13} />
                </Button>
                <Button
                  size="icon-xs"
                  variant="ghost"
                  title="Refresh reconstruction"
                  aria-label="Refresh reconstruction"
                  onClick={() =>
                    viewer.current?.contentWindow?.postMessage({ type: "evidencescene:sync", force: true }, location.origin)
                  }
                >
                  <IconRefresh size={13} />
                </Button>
              </>
            )}
            {activeView === "map" && trail.length > 0 && (
              <Button size="icon-xs" variant="ghost" title="Clear map trail" aria-label="Clear map trail" onClick={clearTrail}>
                <IconEraser size={13} />
              </Button>
            )}
            {activeView === "state" && currentSnapshot && (
              <Button
                type="button"
                size="icon-xs"
                variant="ghost"
                title="Expand raw JSON"
                aria-label="Expand raw JSON"
                onClick={() => setDetailsTab("raw")}
              >
                <IconArrowsMaximize size={13} />
              </Button>
            )}
            {cameras.length > 1 && matchingHost && (
              <Button
                type="button"
                size="icon-xs"
                variant="ghost"
                title="Inspect all cameras"
                aria-label="Inspect all cameras"
                onClick={() => setCameraDialog("all")}
              >
                <IconLayoutGrid size={13} />
              </Button>
            )}
            <Button
              type="button"
              size="icon-xs"
              variant="ghost"
              title="Observation details"
              aria-label="Observation details"
              onClick={() => setDetailsTab(activeView === "state" ? "raw" : activeView === "map" ? "positions" : "overview")}
            >
              <IconLayoutSidebarRight size={13} />
            </Button>
          </div>
        </div>

        {simAvailable && (
          <TabsContent
            value="simulation"
            className="mt-0 flex min-h-0 flex-1 flex-col data-[state=inactive]:hidden"
          >
            {matchingHost ? (
              useWebGLSim ? (
                <Suspense
                  fallback={
                    <LoadingState media label="Loading 3D scene" className="flex h-72 items-center justify-center rounded-lg bg-muted text-muted-foreground min-[960px]:h-full" />
                  }
                >
                  <SimSceneViewer
                    observation={snapshot?.error || resnapshotRequired ||
                      (freshness && !["fresh", "unknown"].includes(freshness)) ? undefined : live?.mcp_telemetry?.scene}
                    observedAt={snapshot?.fetchedAt}
                    observationId={observationId}
                    active={active && activeView === "simulation"}
                    camera={observerCamera}
                    setCamera={setObserverCamera}
                    cameraSyncVersion={cameraSyncVersion}
                    resetVersion={resetVersion}
                    showControls={showSimControls}
                    setShowControls={setShowSimControls}
                    onFallback={() => setWebglFallback(true)}
                    onSwitchToRaster={host?.sim_view_available ? () => setPreferRasterSim(true) : undefined}
                  />
                </Suspense>
              ) : (
                <SimulatorObserver
                  observationId={observationId}
                  active={active && activeView === "simulation"}
                  camera={observerCamera}
                  setCamera={setObserverCamera}
                  showControls={showSimControls}
                  setShowControls={setShowSimControls}
                  onSwitchToWebGL={
                    host?.sim_scene_available
                      ? () => {
                          setPreferRasterSim(false)
                          setWebglFallback(false)
                        }
                      : undefined
                  }
                />
              )
            ) : (
              <div className="flex h-64 items-center justify-center rounded-lg bg-muted min-[960px]:h-full">
                <p role="status" className="muted">
                  Refreshing simulator…
                </p>
              </div>
            )}
          </TabsContent>
        )}

        <TabsContent
          value="twin"
          forceMount
          className="mt-0 flex min-h-0 flex-1 flex-col data-[state=inactive]:hidden"
        >
          {twinMounted && (
            <iframe
              key={host?.active_embodiment?.id || host?.driver || "twin"}
              ref={viewer}
              className="h-72 w-full rounded-lg border-0 bg-muted min-[960px]:h-full min-[960px]:min-h-0 min-[960px]:flex-1"
              src={base + "static/viewer.html?embed=1"}
              title="EvidenceScene reconstruction"
            />
          )}
        </TabsContent>

        <TabsContent
          value="map"
          className="mt-0 flex min-h-0 flex-1 flex-col data-[state=inactive]:hidden"
        >
          {snapshot?.error ? (
            <div className="flex h-64 items-center justify-center rounded-lg bg-muted/60 px-4 pt-11 min-[960px]:h-full">
              <p role="alert">{snapshot.error}</p>
            </div>
          ) : (
            <SceneMap
              snapshot={currentSnapshot}
              trail={trail}
              onInspectPositions={() => setDetailsTab("positions")}
            />
          )}
        </TabsContent>

        <TabsContent
          value="state"
          className="mt-0 flex min-h-0 flex-1 flex-col overflow-hidden data-[state=inactive]:hidden"
        >
          {snapshot?.error ? (
            <div className="flex h-64 items-center justify-center rounded-lg bg-muted/60 px-4 pt-11 min-[960px]:h-full">
              <p role="alert">{snapshot.error}</p>
            </div>
          ) : currentSnapshot ? (
            <CodeView
              lang="json"
              className="max-h-72 min-h-0 flex-1 pt-11 min-[960px]:max-h-none"
              code={JSON.stringify(
                { observation: currentSnapshot.scene_observation, telemetry: currentSnapshot.mcp_telemetry },
                null,
                2
              )}
            />
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg bg-muted/60 pt-11 min-[960px]:h-full">
              <LoadingState media label="Loading host state" />
            </div>
          )}
        </TabsContent>
      </Tabs>

      {previewCameras.length > 0 && matchingHost && (
        <div
          aria-label="Live cameras"
          className={
            previewCameras.length >= 3
              ? "grid shrink-0 grid-cols-2 gap-1.5 min-[960px]:grid-cols-4"
              : previewCameras.length === 2
                ? "grid shrink-0 grid-cols-2 gap-1.5"
                : "grid shrink-0 grid-cols-1 gap-1.5"
          }
        >
          {previewCameras.map((cam, idx) => {
            const isOverflowTile = hiddenCameraCount > 0 && idx === previewCameras.length - 1
            return (
              <button
                key={cam}
                type="button"
                className={
                  "group relative overflow-hidden rounded-lg bg-muted text-left outline-none focus-visible:ring-2 focus-visible:ring-ring " +
                  (previewCameras.length >= 3
                    ? "aspect-[4/3] min-[960px]:h-22 xl:h-26 min-[1440px]:h-28 min-[960px]:aspect-auto"
                    : previewCameras.length === 2
                      ? "aspect-[4/3] min-[960px]:h-32 xl:h-36 min-[1440px]:h-40 min-[960px]:aspect-auto"
                      : "aspect-[4/3] min-[960px]:h-32 xl:h-36 min-[960px]:aspect-auto")
                }
                title={`Inspect ${cam} camera`}
                onClick={() => setCameraDialog(isOverflowTile ? "all" : cam)}
              >
                <CameraFrame
                  path={`camera/${encodeURIComponent(cam)}`}
                  label={cam + " camera"}
                  interval={700}
                  observationId={observationId}
                  active={active}
                  className={previewCameras.length === 1 ? "h-full w-full object-contain" : "h-full w-full object-cover"}
                  fallbackClassName="flex h-full w-full items-center justify-center bg-muted px-2 text-center text-xs text-muted-foreground"
                />
                <span className="absolute bottom-1 left-1 rounded bg-card/85 px-1.5 py-0.5 font-mono text-2xs leading-tight text-foreground backdrop-blur-xs">
                  {cam}
                  {isOverflowTile ? ` +${hiddenCameraCount}` : ""}
                </span>
                <span
                  aria-hidden
                  className="absolute right-1 top-1 rounded bg-card/85 p-0.5 text-foreground opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100"
                >
                  <IconArrowsMaximize size={12} />
                </span>
              </button>
            )
          })}
        </div>
      )}

      <Dialog open={activeDialogCam !== null} onOpenChange={(open) => !open && setCameraDialog(null)}>
        <DialogContent aria-describedby={undefined} className="flex max-h-[calc(100dvh-2rem)] flex-col gap-3 p-4 sm:max-w-4xl">
          <DialogHeader className="pr-8">
            <div className="flex flex-wrap items-center gap-2">
              <DialogTitle className="text-sm">
                {activeDialogCam === "all" ? `Live cameras (${cameras.length})` : `${activeDialogCam} camera`}
              </DialogTitle>
              {freshness && <span className="tag">{freshness.replaceAll("_", " ")}</span>}
              {cameras.length > 1 && (
                <div className="ml-auto flex flex-wrap items-center gap-1">
                  <Button
                    type="button"
                    size="xs"
                    variant={activeDialogCam === "all" ? "default" : "outline"}
                    onClick={() => setCameraDialog("all")}
                  >
                    <IconLayoutGrid size={12} />
                    All ({cameras.length})
                  </Button>
                  {cameras.map((cam) => (
                    <Button
                      key={cam}
                      type="button"
                      size="xs"
                      className="font-mono"
                      variant={activeDialogCam === cam ? "default" : "outline"}
                      onClick={() => setCameraDialog(cam)}
                    >
                      {cam}
                    </Button>
                  ))}
                </div>
              )}
            </div>
          </DialogHeader>

          {activeDialogCam === "all" ? (
            <div className="grid min-h-0 flex-1 grid-cols-1 items-start gap-2 overflow-y-auto sm:grid-cols-2">
              {cameras.map((cam) => (
                <button
                  key={cam}
                  type="button"
                  className="group relative overflow-hidden rounded-lg bg-muted text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => setCameraDialog(cam)}
                >
                  <CameraFrame
                    path={`camera/${encodeURIComponent(cam)}`}
                    label={cam + " camera"}
                    interval={550}
                    observationId={observationId}
                    className="block w-full rounded-lg object-contain"
                    fallbackClassName="flex aspect-video w-full items-center justify-center bg-muted px-2 text-center text-xs text-muted-foreground"
                  />
                  <span className="absolute bottom-1.5 left-1.5 rounded bg-card/85 px-1.5 py-0.5 font-mono text-2xs text-foreground backdrop-blur-xs">
                    {cam}
                  </span>
                  <span
                    aria-hidden
                    className="absolute right-1.5 top-1.5 rounded bg-card/85 p-1 text-foreground opacity-0 transition-opacity group-hover:opacity-100"
                  >
                    <IconArrowsMaximize size={13} />
                  </span>
                </button>
              ))}
            </div>
          ) : activeDialogCam ? (
            <div className="flex max-h-[75dvh] w-full items-center justify-center overflow-hidden rounded-lg bg-muted/60">
              <CameraFrame
                key={activeDialogCam}
                path={`camera/${encodeURIComponent(activeDialogCam)}`}
                label={activeDialogCam + " camera"}
                interval={450}
                observationId={observationId}
                className="max-h-[75dvh] w-full rounded-lg object-contain"
                fallbackClassName="flex aspect-video w-full items-center justify-center bg-muted px-2 text-center text-xs text-muted-foreground"
              />
            </div>
          ) : null}
        </DialogContent>
      </Dialog>

      <ObservationDetailsSheet
        openTab={detailsTab}
        onClose={() => setDetailsTab(null)}
        onTabChange={setDetailsTab}
        host={host}
        snapshot={live}
        trailCount={trail.length}
        onClearTrail={clearTrail}
      />
    </section>
  )
}
