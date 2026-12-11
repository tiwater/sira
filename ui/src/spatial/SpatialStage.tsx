/** Unified Plane 1 SpatialStage: Three.js WebGL2 (ES4 Pillars 1-5) + Multi-Camera Matrix + Epistemic Telemetry. */
import { useState } from "react"
import { Popover } from "radix-ui"
import {
  IconAdjustmentsHorizontal,
  IconBolt,
  IconBox,
  IconLayoutGrid,
  IconRefresh,
  IconRoute,
  IconShieldCheck,
} from "@tabler/icons-react"
import { CodeView } from "../components/code-view"
import { EvidenceBadge } from "../components/evidence-badge"
import { LoadingState } from "../components/loading-state"
import type { SimObjectObservation } from "../components/sim-object-labels"
import { Button } from "../components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "../components/ui/tabs"
import { SimpleTooltip } from "../components/ui/tooltip"
import { invalidateReadCache, request, useRead, type Host, type UnifiedSpatialState } from "../lib/api"
import { useStoredState } from "../lib/storage"
import { CameraMatrixStrip } from "./CameraMatrix"
import { Es4PillarsInspector } from "./Es4PillarsInspector"
import { ThreeSpatialCanvas, type ObserverCamera } from "./ThreeSpatialCanvas"

interface EnvironmentInterference {
  sensor_noise_active?: boolean
  domain_randomization_active?: boolean
  armed_bump_on_approach?: boolean
  armed_slip_on_transit?: string
  camera_occlusion_active?: boolean
}

interface LivePayload {
  observation_id?: string
  environment_interference?: EnvironmentInterference | null
  scene_observation?: {
    status?: string
    freshness_status?: string
    resnapshot_required?: boolean
    raw_snapshot?: Record<string, unknown>
  }
  mcp_telemetry?: {
    scene?: SimObjectObservation
    robot?: Record<string, unknown>
  } | null
}

const defaultCamera: ObserverCamera = { azimuth: 60, elevation: -24, distance: 1.25 }

export function SpatialStage({
  host,
  active = true,
  evoBusy = false,
  standalone = false,
}: {
  host?: Host
  active?: boolean
  evoBusy?: boolean
  standalone?: boolean
}) {
  const [tab, setTab] = useStoredState("sira.spatial.tab", "scene", (v) =>
    v === "scene" || v === "pillars" || v === "state" ? v : undefined
  )
  const [camera, setCamera] = useState<ObserverCamera>(defaultCamera)
  const [showControls, setShowControls] = useState(false)
  const [dialogCam, setDialogCam] = useState<string | null>(null)
  const [showEntities, setShowEntities] = useState(true)
  const [showClearance, setShowClearance] = useState(true)
  const [showTracking, setShowTracking] = useState(true)
  const [showSimObserver, setShowSimObserver] = useState(true)
  const [disturbAlert, setDisturbAlert] = useState<string | null>(null)
  const [disturbBusy, setDisturbBusy] = useState(false)

  async function triggerInterference(kind: string, params: Record<string, unknown> = {}) {
    setDisturbBusy(true)
    setDisturbAlert(null)
    try {
      const res = await request<{ ok?: boolean; status?: string; detail?: string; error?: string }>(
        "execution/interference",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kind, params }),
        }
      )
      if (res && (res.ok === false || res.status === "rejected" || res.error)) {
        setDisturbAlert(res.detail || res.error || "Simulator disturbance rejected.")
      }
      invalidateReadCache("live")
      invalidateReadCache("execution/state")
    } catch (err) {
      setDisturbAlert(err instanceof Error ? err.message : String(err))
    } finally {
      setDisturbBusy(false)
    }
  }

  const pollMs = active ? (evoBusy ? 550 : 1600) : 0
  const liveRead = useRead<LivePayload>("live", 0, pollMs, undefined, { enabled: active, keepPrevious: true })
  const spatialRead = useRead<UnifiedSpatialState>("spatial/state", 0, active ? (evoBusy ? 900 : 2500) : 0, undefined, {
    enabled: active,
    keepPrevious: true,
  })

  const live = liveRead?.data
  const spatial = spatialRead?.data
  const observationId = host?.observation_id ?? spatial?.observation_id ?? live?.observation_id
  const matchingHost = !host?.observation_id || !live?.observation_id || host.observation_id === live.observation_id
  const cameras = host?.cameras ?? spatial?.cameras ?? []
  const simSceneAvailable = Boolean(host?.sim_scene_available ?? spatial?.sim_observer_available)
  const evidenceSource = host?.evidence_source ?? spatial?.evidence_source ?? "unknown"

  const freshness = live?.scene_observation?.freshness_status
  const resnapshotRequired = Boolean(live?.scene_observation?.resnapshot_required)
  const validObservation =
    liveRead?.error || resnapshotRequired || (freshness && !["fresh", "unknown"].includes(freshness))
      ? undefined
      : (live?.mcp_telemetry?.scene ?? (spatial?.mcp_scene as SimObjectObservation | undefined))

  return (
    <section
      className={
        "flex w-full min-w-0 flex-col gap-1.5 " +
        (standalone ? "h-dvh p-2" : "min-[960px]:h-full min-[960px]:min-h-0")
      }
      aria-label="Spatial perception stage"
    >
      <Tabs
        value={tab}
        onValueChange={(v) => setTab(v as "scene" | "pillars" | "state")}
        className="relative flex min-h-0 flex-1 flex-col overflow-hidden rounded-lg bg-muted/40"
      >
        {/* Floating glass HUD header over full-bleed 3D canvas */}
        <div className="pointer-events-none absolute inset-x-2 top-2 z-20 flex flex-wrap items-center justify-between gap-1.5">
          <div className="pointer-events-auto flex items-center gap-1.5 rounded-lg border bg-card/90 p-0.5 shadow-xs backdrop-blur-md">
            <TabsList className="h-6 bg-transparent p-0">
              <TabsTrigger value="scene" className="h-6 px-2 text-xs">
                Scene
              </TabsTrigger>
              <TabsTrigger value="pillars" className="h-6 px-2 text-xs">
                ES4 Pillars
              </TabsTrigger>
              <TabsTrigger value="state" className="h-6 px-2 text-xs">
                State
              </TabsTrigger>
            </TabsList>
            <EvidenceBadge source={evidenceSource} />
          </div>

          <div className="pointer-events-auto flex items-center gap-1 rounded-lg border bg-card/90 px-1 py-0.5 shadow-xs backdrop-blur-md">
            {tab === "scene" && (
              <>
                <SimpleTooltip content="Pillar 1 · 3D Entity OBBs & relations">
                  <Button
                    type="button"
                    size="icon-xs"
                    variant={showEntities ? "secondary" : "ghost"}
                    aria-label="Toggle Pillar 1 entities"
                    onClick={() => setShowEntities((v) => !v)}
                  >
                    <IconBox size={13} />
                  </Button>
                </SimpleTooltip>
                <SimpleTooltip content="Pillar 2/3 · Swept clearance & precision mating">
                  <Button
                    type="button"
                    size="icon-xs"
                    variant={showClearance ? "secondary" : "ghost"}
                    aria-label="Toggle clearance overlay"
                    onClick={() => setShowClearance((v) => !v)}
                  >
                    <IconShieldCheck size={13} />
                  </Button>
                </SimpleTooltip>
                <SimpleTooltip content="Pillar 4 · 4D trajectories & velocity">
                  <Button
                    type="button"
                    size="icon-xs"
                    variant={showTracking ? "secondary" : "ghost"}
                    aria-label="Toggle 4D tracks"
                    onClick={() => setShowTracking((v) => !v)}
                  >
                    <IconRoute size={13} />
                  </Button>
                </SimpleTooltip>
                {simSceneAvailable && (
                  <SimpleTooltip content="Simulator observer mesh (isolated from policy perception)">
                    <Button
                      type="button"
                      size="xs"
                      variant={showSimObserver ? "secondary" : "ghost"}
                      className="h-5 px-1.5 text-2xs"
                      onClick={() => setShowSimObserver((v) => !v)}
                    >
                      Sim
                    </Button>
                  </SimpleTooltip>
                )}
                <SimpleTooltip content="3D camera controls">
                  <Button
                    type="button"
                    size="icon-xs"
                    variant={showControls ? "secondary" : "ghost"}
                    aria-label="3D viewpoint sliders"
                    onClick={() => setShowControls((v) => !v)}
                  >
                    <IconAdjustmentsHorizontal size={13} />
                  </Button>
                </SimpleTooltip>
              </>
            )}
            {cameras.length > 1 && matchingHost && (
              <SimpleTooltip content="All camera feeds">
                <Button
                  type="button"
                  size="icon-xs"
                  variant="ghost"
                  aria-label="Inspect all cameras"
                  onClick={() => setDialogCam("all")}
                >
                  <IconLayoutGrid size={13} />
                </Button>
              </SimpleTooltip>
            )}
            {live?.environment_interference && (
              <Popover.Root>
                <SimpleTooltip content="Simulator disturbances">
                  <Popover.Trigger asChild>
                    <Button
                      type="button"
                      size="icon-xs"
                      variant="ghost"
                      aria-label="Simulator disturbances"
                      disabled={disturbBusy}
                    >
                      <IconBolt size={13} />
                    </Button>
                  </Popover.Trigger>
                </SimpleTooltip>
                <Popover.Portal>
                  <Popover.Content
                    align="end"
                    sideOffset={6}
                    className="z-50 w-56 space-y-1.5 rounded-lg border bg-popover p-2.5 text-xs text-popover-foreground shadow-md"
                  >
                    <p className="font-semibold">Simulator disturbances</p>
                    <div className="grid gap-1">
                      {[
                        { label: "Bump on approach", kind: "arm_bump_on_approach" },
                        { label: "Slip on transit", kind: "arm_slip_on_transit" },
                        { label: "Sensor noise", kind: "toggle_sensor_noise" },
                        { label: "Camera occlusion", kind: "toggle_camera_occlusion" },
                      ].map((item) => (
                        <Button
                          key={item.kind}
                          type="button"
                          size="xs"
                          variant="outline"
                          className="justify-start"
                          disabled={disturbBusy}
                          onClick={() => void triggerInterference(item.kind)}
                        >
                          {item.label}
                        </Button>
                      ))}
                    </div>
                  </Popover.Content>
                </Popover.Portal>
              </Popover.Root>
            )}
            <SimpleTooltip content="Refresh spatial state">
              <Button
                type="button"
                size="icon-xs"
                variant="ghost"
                aria-label="Refresh spatial state"
                onClick={() => {
                  invalidateReadCache("live")
                  invalidateReadCache("spatial/state")
                }}
              >
                <IconRefresh size={13} />
              </Button>
            </SimpleTooltip>
          </div>
        </div>

        {disturbAlert && (
          <div
            role="alert"
            className="absolute inset-x-2 top-11 z-30 flex items-center justify-between gap-2 rounded-md border border-warning/50 bg-card/95 px-2.5 py-1.5 text-xs text-foreground shadow-sm"
          >
            <span>{disturbAlert}</span>
            <Button type="button" size="xs" variant="ghost" onClick={() => setDisturbAlert(null)}>
              Dismiss
            </Button>
          </div>
        )}

        <TabsContent value="scene" forceMount className="mt-0 flex min-h-0 flex-1 flex-col data-[state=inactive]:hidden">
          {matchingHost ? (
            <ThreeSpatialCanvas
              observation={validObservation}
              spatial={spatial}
              observationId={observationId}
              simSceneAvailable={simSceneAvailable}
              showSimObserver={showSimObserver}
              layers={{
                entities: showEntities,
                clearance: showClearance,
                tracking: showTracking,
                surfaces: !(simSceneAvailable && showSimObserver),
                kinematics: !(simSceneAvailable && showSimObserver),
              }}
              active={active && tab === "scene"}
              camera={camera}
              setCamera={setCamera}
              showControls={showControls}
              setShowControls={setShowControls}
            />
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg bg-muted min-[960px]:h-full">
              <p role="status" className="muted">
                Refreshing active host…
              </p>
            </div>
          )}
        </TabsContent>

        <TabsContent value="pillars" className="mt-0 flex min-h-0 flex-1 flex-col overflow-hidden data-[state=inactive]:hidden">
          <Es4PillarsInspector spatial={spatial} />
        </TabsContent>

        <TabsContent value="state" className="mt-0 flex min-h-0 flex-1 flex-col overflow-hidden data-[state=inactive]:hidden">
          {liveRead?.error ? (
            <div className="flex h-64 items-center justify-center rounded-lg bg-muted/60 px-4 pt-11 min-[960px]:h-full">
              <p role="alert">{liveRead.error}</p>
            </div>
          ) : live || spatial ? (
            <CodeView
              lang="json"
              className="max-h-72 min-h-0 flex-1 pt-11 min-[960px]:max-h-none"
              code={JSON.stringify(
                {
                  evidence_source: evidenceSource,
                  cursor: spatial?.cursor ?? null,
                  observation: live?.scene_observation ?? spatial?.scene_observation,
                  telemetry: live?.mcp_telemetry ?? { scene: spatial?.mcp_scene, robot: spatial?.mcp_robot },
                },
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

      {cameras.length > 0 && matchingHost && (
        <CameraMatrixStrip
          cameras={cameras}
          observationId={observationId}
          active={active}
          dialogCam={dialogCam}
          setDialogCam={setDialogCam}
        />
      )}
    </section>
  )
}
