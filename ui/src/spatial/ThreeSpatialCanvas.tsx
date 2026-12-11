/** Unified Three.js WebGL2 3D Spatial Viewport (ES4 Pillars 1-5 + Robot Kinematics + Optional Sim Observer). */
import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react"
import * as THREE from "three"
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js"
import { IconX } from "@tabler/icons-react"
import { LoadingState } from "../components/loading-state"
import { SimObjectLabels, type SimObjectObservation } from "../components/sim-object-labels"
import { Button } from "../components/ui/button"
import { SimpleTooltip } from "../components/ui/tooltip"
import { base, type UnifiedSpatialState } from "../lib/api"
import { useStoredState } from "../lib/storage"
import { matchesObservationHeader } from "./CameraMatrix"
import { Es4SpatialOverlay, type SpatialLayerVisibility } from "./es4-overlay-group"
import { parseBinarySimMesh } from "./mesh-codecs"
import {
  applyMujocoCamera,
  buildPrimitiveGeometry,
  meshBufferCache,
  observerControls,
  wrapAzimuth,
  type ObserverCamera,
  type SimGeomDesc,
  type SimSceneManifest,
  type SimScenePoses,
} from "./sim-scene-helpers"

export type { ObserverCamera }

export function ThreeSpatialCanvas({
  observation,
  spatial,
  observationId,
  simSceneAvailable,
  showSimObserver,
  layers,
  active,
  camera,
  setCamera,
  showControls,
  setShowControls,
}: {
  observation?: SimObjectObservation
  spatial?: UnifiedSpatialState
  observationId?: string
  simSceneAvailable: boolean
  showSimObserver: boolean
  layers: SpatialLayerVisibility
  active: boolean
  camera: ObserverCamera
  setCamera: Dispatch<SetStateAction<ObserverCamera>>
  showControls: boolean
  setShowControls: Dispatch<SetStateAction<boolean>>
}) {
  const mountRef = useRef<HTMLDivElement>(null)
  const labelLayer = useRef<HTMLDivElement>(null)
  const overlayRef = useRef<Es4SpatialOverlay | null>(null)
  const simGroupRef = useRef<THREE.Group | null>(null)
  const observationRef = useRef(observation)
  observationRef.current = observation
  const activeRef = useRef(active)
  activeRef.current = active
  const initialCameraRef = useRef(camera)
  const [status, setStatus] = useState<"loading" | "detailing" | "ready">(simSceneAvailable ? "loading" : "ready")
  const [readout, setReadout] = useState<ObserverCamera>(camera)
  const [showLabels, setShowLabels] = useStoredState("sira.spatial.labels", true, (v) => (typeof v === "boolean" ? v : undefined))
  const showLabelsRef = useRef(showLabels)
  showLabelsRef.current = showLabels
  const controlsApiRef = useRef<{
    applyCamera: (c: ObserverCamera, reset: boolean) => void
    resetHome: () => ObserverCamera
  } | null>(null)

  useEffect(() => {
    overlayRef.current?.setLayerVisibility(layers)
  }, [layers])

  useEffect(() => {
    overlayRef.current?.update(spatial)
  }, [spatial])

  useEffect(() => {
    if (simGroupRef.current) simGroupRef.current.visible = showSimObserver
  }, [showSimObserver])

  useEffect(() => {
    const container = mountRef.current
    const labelHost = labelLayer.current
    if (!container || !labelHost) return
    const el: HTMLDivElement = container

    let disposed = false
    let rafId = 0
    let poseTimer: ReturnType<typeof setTimeout> | undefined
    const controller = new AbortController()
    const ownedGeoms: THREE.BufferGeometry[] = []
    const ownedMats: THREE.Material[] = []
    const ownedTex: THREE.Texture[] = []

    const scene = new THREE.Scene()
    scene.background = new THREE.Color(0x161d27)
    const grid = new THREE.GridHelper(2.4, 24, 0x2a3b4e, 0x1f2b3a)
    grid.rotation.x = Math.PI / 2
    scene.add(grid)

    const simGroup = new THREE.Group()
    simGroup.visible = showSimObserver
    simGroupRef.current = simGroup
    scene.add(simGroup)

    const es4Overlay = new Es4SpatialOverlay(base)
    es4Overlay.setLayerVisibility(layers)
    es4Overlay.update(spatial)
    overlayRef.current = es4Overlay
    scene.add(es4Overlay.root)

    const threeCam = new THREE.PerspectiveCamera(45, Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight), 0.02, 25)
    threeCam.up.set(0, 0, 1)

    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" })
    } catch {
      setStatus("ready")
      return
    }
    renderer.domElement.className = "block h-full w-full"
    renderer.domElement.style.display = "block"
    renderer.domElement.style.width = "100%"
    renderer.domElement.style.height = "100%"
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setSize(Math.max(1, container.clientWidth), Math.max(1, container.clientHeight), false)
    renderer.outputColorSpace = THREE.SRGBColorSpace
    container.replaceChildren(renderer.domElement)

    scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 1.05))
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35)
    keyLight.position.set(-1.1, -0.95, 2.2)
    scene.add(keyLight)

    const controls = new OrbitControls(threeCam, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.12
    controls.minDistance = 0.2
    controls.maxDistance = 6.0
    const defaultLookat = new THREE.Vector3(0.28, 0, 0.85)
    let homeCamera: ObserverCamera = { ...initialCameraRef.current }
    applyMujocoCamera(threeCam, controls, defaultLookat, homeCamera, true)
    controlsApiRef.current = {
      applyCamera: (next, reset) => applyMujocoCamera(threeCam, controls, defaultLookat, next, reset),
      resetHome: () => {
        applyMujocoCamera(threeCam, controls, defaultLookat, homeCamera, true)
        return homeCamera
      },
    }

    const syncReadoutFromCamera = () => {
      const dx = controls.target.x - threeCam.position.x
      const dy = controls.target.y - threeCam.position.y
      const dz = controls.target.z - threeCam.position.z
      const dist = Math.max(0.2, Math.hypot(dx, dy, dz))
      const az = wrapAzimuth(THREE.MathUtils.radToDeg(Math.atan2(dy, dx)))
      const elDeg = Math.max(-89, Math.min(0, Math.round(THREE.MathUtils.radToDeg(Math.asin(Math.max(-1, Math.min(1, dz / dist)))))))
      const synced: ObserverCamera = {
        azimuth: az,
        elevation: elDeg,
        distance: Math.round(dist * 100) / 100,
      }
      setReadout(synced)
      setCamera(synced)
    }
    controls.addEventListener("end", syncReadoutFromCamera)

    const labels = new SimObjectLabels(labelHost)
    const sizeVec = new THREE.Vector2()
    const geomMeshes = new Map<number, { mesh: THREE.Mesh; material: THREE.MeshStandardMaterial }>()
    let manifestHash = ""
    let manifestBound = !simSceneAvailable
    let poseValid = !simSceneAvailable
    let latestPoseStep: number | undefined
    let poseObjectObs: SimObjectObservation | undefined

    const resizeObserver = new ResizeObserver(() => {
      if (disposed) return
      const w = Math.max(1, container.clientWidth)
      const h = Math.max(1, container.clientHeight)
      threeCam.aspect = w / h
      threeCam.updateProjectionMatrix()
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
      renderer.setSize(w, h, false)
    })
    resizeObserver.observe(container)

    function renderLoop() {
      if (disposed) return
      controls.update()
      renderer.render(scene, threeCam)
      const w = el.clientWidth
      const h = el.clientHeight
      if (w > 2 && h > 2) {
        sizeVec.set(w, h)
        const liveObs = poseObjectObs ?? observationRef.current
        const stepMatches =
          !simSceneAvailable ||
          poseObjectObs !== undefined ||
          liveObs?.step_seq === undefined ||
          latestPoseStep === undefined ||
          liveObs.step_seq === latestPoseStep
        const canLabel =
          showLabelsRef.current &&
          manifestBound &&
          poseValid &&
          stepMatches &&
          liveObs?.status !== "insufficient_observability"
        labels.update(canLabel ? liveObs : undefined, threeCam, sizeVec, geomMeshes)
      }
      rafId = requestAnimationFrame(renderLoop)
    }
    rafId = requestAnimationFrame(renderLoop)

    function scheduleNextPose() {
      if (disposed || !simSceneAvailable) return
      poseTimer = setTimeout(() => {
        if (activeRef.current) void pollPoses(false)
        else scheduleNextPose()
      }, 120)
    }

    async function pollPoses(first: boolean, prefetchedResp?: Promise<Response | null>) {
      if (disposed || !simSceneAvailable) return
      try {
        const resp =
          (prefetchedResp ? await prefetchedResp : null) ??
          (await fetch(base + "api/sim-scene/poses", { signal: controller.signal, cache: "no-store" }))
        if (!resp.ok || !matchesObservationHeader(resp.headers, observationId)) throw new Error("Pose mismatch")
        const poses = (await resp.json()) as SimScenePoses
        if (disposed) return
        if (manifestHash && poses.scene_hash && poses.scene_hash !== manifestHash) {
          poseValid = false
        } else {
          poseValid = true
          latestPoseStep = poses.step_seq
          poseObjectObs = poses.object_observation
          const ids = poses.geom_ids ?? []
          for (let i = 0; i < ids.length; i++) {
            const entry = geomMeshes.get(ids[i])
            if (!entry) continue
            const p = i * 3
            const q = i * 4
            entry.mesh.position.set(poses.pos[p], poses.pos[p + 1], poses.pos[p + 2])
            entry.mesh.quaternion.set(poses.quat[q + 1], poses.quat[q + 2], poses.quat[q + 3], poses.quat[q])
            if (poses.alpha && Number.isFinite(poses.alpha[i])) {
              entry.material.opacity = poses.alpha[i]
              entry.material.transparent = poses.alpha[i] < 0.99
            }
            entry.mesh.visible = true
          }
        }
      } catch {
        poseValid = false
      } finally {
        if (!first) scheduleNextPose()
      }
    }

    async function initSimObserver() {
      if (!simSceneAvailable) {
        setStatus("ready")
        return
      }
      try {
        // Fetch manifest and initial poses in parallel to eliminate one full RTT before first live label/pose frame.
        const firstPosePromise: Promise<Response | null> = fetch(base + "api/sim-scene/poses", {
          signal: controller.signal,
          cache: "no-store",
        }).catch(() => null)
        const resp = await fetch(base + "api/sim-scene/manifest", { signal: controller.signal, cache: "no-store" })
        if (!resp.ok) throw new Error("Manifest unavailable")
        manifestBound = matchesObservationHeader(resp.headers, observationId)
        const manifest = (await resp.json()) as SimSceneManifest
        if (disposed) return
        manifestHash = manifest.scene_hash || ""
        if (Array.isArray(manifest.default_camera?.lookat)) {
          defaultLookat.set(...manifest.default_camera.lookat)
          grid.position.z = Math.max(0, defaultLookat.z - 0.12)
          homeCamera = {
            azimuth: manifest.default_camera.azimuth ?? homeCamera.azimuth,
            elevation: manifest.default_camera.elevation ?? homeCamera.elevation,
            distance: manifest.default_camera.distance ?? homeCamera.distance,
          }
          applyMujocoCamera(threeCam, controls, defaultLookat, homeCamera, true)
          setReadout(homeCamera)
        }

        const mats = manifest.materials ?? {}
        function addGeom(desc: SimGeomDesc, geom: THREE.BufferGeometry) {
          const matDesc = desc.mat_id !== null ? mats[String(desc.mat_id)] : undefined
          const [r, g, b, a] = matDesc ? matDesc.rgba : desc.rgba
          const mat = new THREE.MeshStandardMaterial({
            color: new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace),
            roughness: 0.55,
            metalness: 0.15,
            transparent: a < 0.99,
            opacity: a,
          })
          ownedMats.push(mat)
          const mesh = new THREE.Mesh(geom, mat)
          mesh.name = desc.name
          mesh.visible = false
          simGroup.add(mesh)
          geomMeshes.set(desc.id, { mesh, material: mat })
        }

        for (const desc of (manifest.geoms ?? []).filter((g) => g.type !== "mesh")) {
          const g = buildPrimitiveGeometry(desc)
          ownedGeoms.push(g)
          addGeom(desc, g)
        }
        await pollPoses(true, firstPosePromise)
        if (disposed) return
        setStatus("detailing")

        const meshTasks = Object.values(manifest.meshes ?? {}).map(async (meta) => {
          const ck = `${manifestHash}:${meta.id}:${meta.etag}`
          let buf = meshBufferCache.get(ck)
          if (!buf) {
            const mr = await fetch(`${base}api/sim-scene/mesh/${meta.id}?s=${manifestHash}&v=${meta.etag}`, { signal: controller.signal })
            if (!mr.ok) return
            buf = await mr.arrayBuffer()
            meshBufferCache.set(ck, buf)
          }
          if (disposed) return
          const g = parseBinarySimMesh(buf)
          if (!g) return
          ownedGeoms.push(g)
          for (const desc of (manifest.geoms ?? []).filter((d) => d.type === "mesh" && d.mesh_id === meta.id)) {
            addGeom(desc, g)
          }
        })

        const loadedTex = new Map<number, THREE.Texture>()
        const texTasks = Object.values(manifest.textures ?? {}).map(async (tm) => {
          try {
            const tr = await fetch(`${base}api/sim-scene/tex/${tm.id}?s=${manifestHash}&v=${tm.etag}`, { signal: controller.signal })
            if (!tr.ok) return
            const bmp = await createImageBitmap(await tr.blob())
            if (disposed) {
              bmp.close()
              return
            }
            const tex = new THREE.Texture(bmp)
            tex.colorSpace = THREE.SRGBColorSpace
            tex.wrapS = THREE.RepeatWrapping
            tex.wrapT = THREE.RepeatWrapping
            tex.needsUpdate = true
            ownedTex.push(tex)
            loadedTex.set(tm.id, tex)
          } catch {}
        })

        await Promise.all([...meshTasks, ...texTasks])
        if (disposed) return
        for (const desc of manifest.geoms ?? []) {
          const entry = geomMeshes.get(desc.id)
          const mat = desc.mat_id !== null ? mats[String(desc.mat_id)] : undefined
          if (!entry || !mat || mat.tex_id === null) continue
          const t = loadedTex.get(mat.tex_id)
          if (t) {
            entry.material.map = t
            entry.material.needsUpdate = true
          }
        }
        setStatus("ready")
        void pollPoses(false)
      } catch {
        if (!disposed) setStatus("ready")
      }
    }

    void initSimObserver()

    return () => {
      disposed = true
      overlayRef.current = null
      simGroupRef.current = null
      controlsApiRef.current = null
      controller.abort()
      clearTimeout(poseTimer)
      cancelAnimationFrame(rafId)
      resizeObserver.disconnect()
      labels.dispose()
      es4Overlay.dispose()
      controls.removeEventListener("end", syncReadoutFromCamera)
      controls.dispose()
      ownedGeoms.forEach((g) => g.dispose())
      ownedMats.forEach((m) => m.dispose())
      ownedTex.forEach((t) => t.dispose())
      renderer.dispose()
    }
  }, [observationId, simSceneAvailable])

  return (
    <div
      tabIndex={0}
      aria-label="Simulator observer viewport"
      className="relative flex h-72 w-full touch-none cursor-grab items-center justify-center overflow-hidden rounded-lg bg-[#161d27] outline-none focus-visible:ring-2 focus-visible:ring-ring active:cursor-grabbing select-none min-[960px]:h-full min-[960px]:min-h-0"
      title="Drag to orbit · Right-drag to pan · Scroll to zoom"
      onKeyDown={(e) => {
        if (e.target !== e.currentTarget) return
        const apply = (fn: (c: ObserverCamera) => ObserverCamera, reset = false) => {
          e.preventDefault()
          setCamera((c) => {
            const next = fn(c)
            controlsApiRef.current?.applyCamera(next, reset)
            setReadout(next)
            return next
          })
        }
        if (e.key === "ArrowLeft") apply((c) => ({ ...c, azimuth: wrapAzimuth(c.azimuth - 5) }))
        else if (e.key === "ArrowRight") apply((c) => ({ ...c, azimuth: wrapAzimuth(c.azimuth + 5) }))
        else if (e.key === "ArrowUp") apply((c) => ({ ...c, elevation: Math.min(0, c.elevation + 3) }))
        else if (e.key === "ArrowDown") apply((c) => ({ ...c, elevation: Math.max(-89, c.elevation - 3) }))
        else if (e.key === "+" || e.key === "=") apply((c) => ({ ...c, distance: Math.round(Math.max(0.25, c.distance - 0.08) * 100) / 100 }))
        else if (e.key === "-") apply((c) => ({ ...c, distance: Math.round(Math.min(4, c.distance + 0.08) * 100) / 100 }))
        else if (e.key === "0") {
          e.preventDefault()
          const home = controlsApiRef.current?.resetHome() ?? { azimuth: 60, elevation: -24, distance: 1.25 }
          setReadout(home)
          setCamera(home)
        }
      }}
    >
      <div ref={mountRef} className="h-full w-full" />
      <div ref={labelLayer} className="pointer-events-none absolute inset-0 overflow-hidden" aria-label="Simulator object observations" role="group" />
      {status === "detailing" && (
        <span role="status" className="pointer-events-none absolute inset-x-0 top-12 mx-auto w-fit rounded bg-card/90 px-2 py-0.5 text-xs">
          Loading scene geometry and textures…
        </span>
      )}
      {status !== "loading" && (
        <Button
          type="button"
          size="xs"
          variant="outline"
          aria-pressed={showLabels}
          onClick={() => setShowLabels((v) => !v)}
          className={"absolute right-2 bg-card/90 " + (showControls ? "top-12" : "bottom-1.5")}
          title="Toggle projected object observation labels"
        >
          Object labels
        </Button>
      )}
      {status === "loading" && (
        <LoadingState
          media
          label="Loading 3D scene"
          className="pointer-events-none absolute inset-0 flex items-center justify-center bg-[#161d27]/80 text-xs text-slate-300"
        />
      )}
      {!showControls && (
        <SimpleTooltip content="Click or press 0 to reset camera">
          <button
            type="button"
            onClick={() => {
              const home = controlsApiRef.current?.resetHome() ?? { azimuth: 60, elevation: -24, distance: 1.25 }
              setReadout(home)
              setCamera(home)
            }}
            className="absolute bottom-1.5 left-1.5 flex items-center gap-1.5 rounded bg-card/80 px-1.5 py-0.5 font-mono text-2xs text-foreground tabular-nums backdrop-blur-xs transition-colors hover:bg-card"
          >
            <span>
              3D · {readout.azimuth}° · {readout.elevation}° · {readout.distance.toFixed(2)}m
            </span>
            {simSceneAvailable && showSimObserver && <span className="text-warning">· Sim</span>}
          </button>
        </SimpleTooltip>
      )}
      {showControls && (
        <div
          className="absolute inset-x-2 bottom-2 z-10 rounded-lg border bg-card/95 p-2 shadow-md backdrop-blur-sm"
          onPointerDown={(e) => e.stopPropagation()}
          onWheel={(e) => e.stopPropagation()}
        >
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <span className="text-xs font-medium">3D Spatial Stage Controls</span>
            <Button size="icon-xs" variant="ghost" aria-label="Close camera sliders" onClick={() => setShowControls(false)}>
              <IconX size={12} />
            </Button>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {observerControls.map(({ key, label, min, max, step, unit }) => (
              <label key={key} className="min-w-0 text-xs">
                <span className="flex items-center justify-between gap-1 text-muted-foreground">
                  <span>{label}</span>
                  <output className="font-mono tabular-nums text-foreground">
                    {key === "distance" ? readout[key].toFixed(2) : readout[key]}
                    {unit}
                  </output>
                </span>
                <input
                  type="range"
                  className="mt-0.5 w-full accent-primary"
                  min={min}
                  max={max}
                  step={step}
                  value={readout[key]}
                  aria-label={label}
                  onChange={(ev) => {
                    const next = { ...readout, [key]: Number(ev.target.value) }
                    setReadout(next)
                    setCamera(next)
                    controlsApiRef.current?.applyCamera(next, false)
                  }}
                />
              </label>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
