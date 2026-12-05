import { LoadingState } from "./loading-state"
import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react"
import * as THREE from "three"
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js"
import { IconX } from "@tabler/icons-react"
import { Button } from "./ui/button"
import { SimObjectLabels, type SimObjectObservation } from "./sim-object-labels"
import { normalizeSceneObjects } from "./scene-map"
import { base } from "../lib/api"
import { useStoredState } from "../lib/storage"

export type ObserverCamera = {
  azimuth: number
  elevation: number
  distance: number
}

const observerControls = [
  { key: "azimuth", label: "Orbit", min: -180, max: 180, step: 1, unit: "°" },
  { key: "elevation", label: "Elevation", min: -89, max: 0, step: 1, unit: "°" },
  { key: "distance", label: "Distance", min: 0.25, max: 4, step: 0.05, unit: "m" },
] as const

interface SimGeomDesc {
  id: number
  name: string
  type: "plane" | "box" | "sphere" | "capsule" | "cylinder" | "ellipsoid" | "mesh"
  size: [number, number, number]
  mat_id: number | null
  rgba: [number, number, number, number]
  mesh_id: number | null
}

interface SimMaterialDesc {
  id: number
  rgba: [number, number, number, number]
  specular: number
  shininess: number
  reflectance: number
  tex_id: number | null
  tex_repeat: [number, number]
}

interface SimSceneManifest {
  schema: string
  scene_hash: string
  default_camera: {
    lookat: [number, number, number]
    azimuth: number
    elevation: number
    distance: number
  }
  geoms: SimGeomDesc[]
  materials: Record<string, SimMaterialDesc>
  meshes: Record<string, { id: number; name: string; vert_count: number; face_count: number; etag: string }>
  textures: Record<string, { id: number; width: number; height: number; etag: string }>
}

interface SimScenePoses {
  object_observation?: SimObjectObservation
  scene_hash: string
  step_seq: number
  geom_ids: number[]
  pos: number[]
  quat: number[]
  alpha: number[]
}

const meshBufferCache = new Map<string, ArrayBuffer>()

function parseTxsmMesh(buffer: ArrayBuffer): THREE.BufferGeometry | null {
  if (buffer.byteLength < 16) return null
  const dv = new DataView(buffer)
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3))
  if (magic !== "TXSM") return null
  const vertCount = dv.getUint32(4, true)
  const faceCount = dv.getUint32(8, true)
  const indexBytes = dv.getUint32(12, true)
  const vertByteLen = vertCount * 3 * 4
  const idxByteLen = faceCount * 3 * indexBytes
  if (16 + vertByteLen + idxByteLen > buffer.byteLength) return null

  const positions = new Float32Array(buffer.slice(16, 16 + vertByteLen))
  const idxOffset = 16 + vertByteLen
  const indices =
    indexBytes === 2
      ? new Uint16Array(buffer.slice(idxOffset, idxOffset + idxByteLen))
      : new Uint32Array(buffer.slice(idxOffset, idxOffset + idxByteLen))

  const geom = new THREE.BufferGeometry()
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3))
  geom.setIndex(new THREE.BufferAttribute(indices, 1))
  geom.computeVertexNormals()
  return geom
}

function buildPrimitiveGeometry(desc: SimGeomDesc): THREE.BufferGeometry {
  const [sx, sy, sz] = desc.size
  switch (desc.type) {
    case "plane": {
      const w = sx > 0 ? sx * 2 : 10
      const h = sy > 0 ? sy * 2 : 10
      return new THREE.PlaneGeometry(w, h)
    }
    case "box":
      return new THREE.BoxGeometry(sx * 2, sy * 2, sz * 2)
    case "sphere":
      return new THREE.SphereGeometry(sx, 28, 20)
    case "ellipsoid": {
      const g = new THREE.SphereGeometry(1, 28, 20)
      g.scale(sx, sy, sz)
      return g
    }
    case "cylinder": {
      const g = new THREE.CylinderGeometry(sx, sx, sy * 2, 36)
      g.rotateX(Math.PI / 2)
      return g
    }
    case "capsule": {
      const g = new THREE.CapsuleGeometry(sx, sy * 2, 12, 24)
      g.rotateX(Math.PI / 2)
      return g
    }
    default:
      return new THREE.BoxGeometry(0.04, 0.04, 0.04)
  }
}

function applyMujocoCamera(
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls,
  lookat: THREE.Vector3,
  obs: ObserverCamera,
  resetTarget: boolean
) {
  if (resetTarget) {
    controls.target.copy(lookat)
  }
  const az = THREE.MathUtils.degToRad(obs.azimuth)
  const el = THREE.MathUtils.degToRad(obs.elevation)
  const cosEl = Math.cos(el)
  const d = obs.distance
  camera.position.set(
    controls.target.x - d * cosEl * Math.cos(az),
    controls.target.y - d * cosEl * Math.sin(az),
    controls.target.z - d * Math.sin(el)
  )
  camera.lookAt(controls.target)
  controls.update()
}

function readMujocoCamera(camera: THREE.PerspectiveCamera, target: THREE.Vector3): ObserverCamera {
  const dx = target.x - camera.position.x
  const dy = target.y - camera.position.y
  const dz = target.z - camera.position.z
  const dist = Math.max(0.25, Math.min(4, Math.hypot(dx, dy, dz)))
  const el = Math.round(THREE.MathUtils.radToDeg(Math.asin(Math.max(-1, Math.min(1, dz / dist)))))
  const az = Math.round(THREE.MathUtils.radToDeg(Math.atan2(dy, dx)))
  return {
    azimuth: Math.max(-180, Math.min(180, az)),
    elevation: Math.max(-89, Math.min(0, el)),
    distance: Math.round(dist * 100) / 100,
  }
}

function wrapAzimuth(deg: number) {
  const wrapped = ((((deg + 180) % 360) + 360) % 360) - 180
  return wrapped === -180 && deg > 0 ? 180 : Math.round(wrapped)
}

export default function SimSceneViewer({
  observationId, observation, observedAt,
  active = true,
  camera,
  setCamera,
  cameraSyncVersion,
  resetVersion,
  showControls,
  setShowControls,
  onFallback,
  onSwitchToRaster,
}: {
  observationId?: string
  observation?: SimObjectObservation
  observedAt?: number
  active?: boolean
  camera: ObserverCamera
  setCamera: Dispatch<SetStateAction<ObserverCamera>>
  cameraSyncVersion: number
  resetVersion: number
  showControls: boolean
  setShowControls: Dispatch<SetStateAction<boolean>>
  onFallback: () => void
  onSwitchToRaster?: () => void
}) {
  const labelLayer = useRef<HTMLDivElement>(null)
  const [showLabels, setShowLabels] = useStoredState("sira.sim.showLabels", true, (v) => (typeof v === "boolean" ? v : undefined))
  const labelInput = useRef({showLabels, observation, observedAt})
  labelInput.current = {showLabels, observation, observedAt}
  const mountRef = useRef<HTMLDivElement>(null)
  const [status, setStatus] = useState<"loading" | "detailing" | "ready">("loading")
  const [readout, setReadout] = useState<ObserverCamera>(camera)
  const activeRef = useRef(active)
  activeRef.current = active
  const lifecycleRef = useRef<{ setActive: (next: boolean) => void } | null>(null)
  const controlsApiRef = useRef<{
    applyCamera: (next: ObserverCamera, resetTarget: boolean) => void
  } | null>(null)
  const initialCameraRef = useRef(camera)
  initialCameraRef.current = camera
  const onFallbackRef = useRef(onFallback)
  onFallbackRef.current = onFallback

  useEffect(() => {
    lifecycleRef.current?.setActive(active)
  }, [active])

  // Sync programmatic slider / reset / keyboard camera changes into Three.js camera
  const prevSyncRef = useRef(cameraSyncVersion)
  const prevResetRef = useRef(resetVersion)
  useEffect(() => {
    const didReset = resetVersion !== prevResetRef.current
    const didSync = cameraSyncVersion !== prevSyncRef.current
    prevResetRef.current = resetVersion
    prevSyncRef.current = cameraSyncVersion
    if ((didSync || didReset) && controlsApiRef.current) {
      controlsApiRef.current.applyCamera(camera, didReset)
      setReadout(camera)
    }
  }, [camera, cameraSyncVersion, resetVersion])

  useEffect(() => {
    const container = mountRef.current
    if (!container) return

    let disposed = false
    const controller = new AbortController()
    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance", alpha: false })
    } catch {
      onFallbackRef.current()
      return
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.08
    renderer.shadowMap.enabled = true
    renderer.shadowMap.type = THREE.PCFSoftShadowMap
    renderer.domElement.style.display = "block"
    renderer.domElement.style.width = "100%"
    renderer.domElement.style.height = "100%"
    container.replaceChildren(renderer.domElement)

    const scene = new THREE.Scene()
    scene.background = new THREE.Color("#1c2331")

    const w0 = Math.max(1, container.clientWidth)
    const h0 = Math.max(1, container.clientHeight)
    const threeCam = new THREE.PerspectiveCamera(42, w0 / h0, 0.02, 25)
    threeCam.up.set(0, 0, 1)
    renderer.setSize(w0, h0, false)

    const controls = new OrbitControls(threeCam, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.085
    controls.rotateSpeed = 0.85
    controls.zoomSpeed = 1.05
    controls.panSpeed = 0.75
    controls.screenSpacePanning = true
    controls.minDistance = 0.25
    controls.maxDistance = 4.0
    controls.minPolarAngle = 0.02
    controls.maxPolarAngle = Math.PI * 0.495

    const defaultLookat = new THREE.Vector3(0.32, 0, 1.1)
    applyMujocoCamera(threeCam, controls, defaultLookat, initialCameraRef.current, true)

    // Studio lighting with crisp soft shadows
    const hemi = new THREE.HemisphereLight(0xfff9f2, 0x3b332d, 0.95)
    hemi.position.set(0, 0, 4)
    scene.add(hemi)

    const keyLight = new THREE.DirectionalLight(0xfffaf0, 1.55)
    keyLight.position.set(-0.9, -0.8, 3.1)
    keyLight.castShadow = true
    keyLight.shadow.mapSize.set(2048, 2048)
    keyLight.shadow.camera.near = 0.5
    keyLight.shadow.camera.far = 7.5
    keyLight.shadow.camera.left = -1.25
    keyLight.shadow.camera.right = 1.25
    keyLight.shadow.camera.top = 1.25
    keyLight.shadow.camera.bottom = -1.25
    keyLight.shadow.bias = -0.0004
    keyLight.shadow.normalBias = 0.014
    scene.add(keyLight)
    scene.add(keyLight.target)

    const fillLight = new THREE.DirectionalLight(0xd9e6ff, 0.55)
    fillLight.position.set(1.6, 1.4, 2.2)
    scene.add(fillLight)

    const rimLight = new THREE.DirectionalLight(0xffe9d4, 0.35)
    rimLight.position.set(0.4, -1.8, 1.6)
    scene.add(rimLight)

    const ownedGeometries: THREE.BufferGeometry[] = []
    const ownedMaterials: THREE.Material[] = []
    const ownedTextures: THREE.Texture[] = []
    const geomMeshes = new Map<
      number,
      {
        mesh: THREE.Mesh
        material: THREE.MeshStandardMaterial
        targetPos: THREE.Vector3
        targetQuat: THREE.Quaternion
        hasPose: boolean
      }
    >()

    controlsApiRef.current = {
      applyCamera(next: ObserverCamera, resetTarget: boolean) {
        applyMujocoCamera(threeCam, controls, defaultLookat, next, resetTarget)
      },
    }

    let lastReadoutTs = 0
    controls.addEventListener("change", () => {
      const now = performance.now()
      if (now - lastReadoutTs < 50) return
      lastReadoutTs = now
      setReadout(readMujocoCamera(threeCam, controls.target))
    })
    controls.addEventListener("end", () => {
      const next = readMujocoCamera(threeCam, controls.target)
      setReadout(next)
      setCamera((cur) =>
        cur.azimuth === next.azimuth && cur.elevation === next.elevation && cur.distance === next.distance ? cur : next
      )
    })

    const resizeObserver = new ResizeObserver((entries) => {
      if (disposed) return
      const rect = entries[0]?.contentRect
      if (!rect || rect.width < 2 || rect.height < 2) return
      threeCam.aspect = rect.width / rect.height
      threeCam.updateProjectionMatrix()
      renderer.setSize(rect.width, rect.height, false)
    })
    resizeObserver.observe(container)

    const layer = labelLayer.current!
    const labels = new SimObjectLabels(layer)
    const lastMatrix = new THREE.Matrix4()
    const lastProjection = new THREE.Matrix4()
    let lastSample: SimObjectObservation | undefined
    const lastSize = new THREE.Vector2()
    const labelNote = document.createElement("span")
    labelNote.className = "absolute right-2 bottom-9 rounded bg-card/90 px-2 py-0.5 text-2xs text-foreground"
    labelNote.hidden = true
    layer.append(labelNote)
    const size = new THREE.Vector2()
    let manifestHash: string | undefined
    let manifestBound = false
    let pose: SimScenePoses | undefined
    let poseTime = 0
    let rafId = 0
    let sceneReady = false
    const renderLoop = () => {
      if (disposed || !activeRef.current) {
        rafId = 0
        return
      }
      rafId = requestAnimationFrame(renderLoop)
      controls.update()
      for (const entry of geomMeshes.values()) {
        if (!entry.hasPose) continue
        if (entry.mesh.position.distanceToSquared(entry.targetPos) > 0.09) {
          entry.mesh.position.copy(entry.targetPos)
          entry.mesh.quaternion.copy(entry.targetQuat)
        } else {
          entry.mesh.position.lerp(entry.targetPos, 0.42)
          entry.mesh.quaternion.slerp(entry.targetQuat, 0.42)
        }
      }
      // Legacy hosts publish observations separately. Join on host identity, scene
      // revision and coordinate frame; never guess which geometry a label belongs to.
      const input = labelInput.current
      const sample = pose?.object_observation ?? (Date.now() - (input.observedAt ?? 0) < 6000 ? input.observation : undefined)
      const aligned = input.showLabels && pose && sample && performance.now() - poseTime < 1800 &&
        sample.evidence_source === "simulator" && sample.frame_id === "sim_world" &&
        (!sample.status || ["ok", "insufficient_observability"].includes(sample.status)) && Number.isSafeInteger(sample.step_seq) && sample.step_seq === pose.step_seq
      threeCam.updateMatrixWorld()
      renderer.getSize(size)
      const visibleSample = aligned && sample.status !== "insufficient_observability" ? sample : undefined
      if (visibleSample !== lastSample || !lastMatrix.equals(threeCam.matrixWorld) ||
          !lastProjection.equals(threeCam.projectionMatrix) || !lastSize.equals(size)) {
        labels.update(visibleSample, threeCam, size, geomMeshes)
        lastSample = visibleSample
        lastMatrix.copy(threeCam.matrixWorld)
        lastProjection.copy(threeCam.projectionMatrix)
        lastSize.copy(size)
      }
      const note = !input.showLabels || !sceneReady ? "" : !aligned ? "Waiting for matched observation"
        : sample.status === "insufficient_observability" ? "Observation obstructed"
        : !normalizeSceneObjects(sample.objects).length ? "No objects reported" : ""
      if (labelNote.textContent !== note) {
        labelNote.textContent = note
        labelNote.hidden = !note
      }
      renderer.render(scene, threeCam)
    }
    if (activeRef.current) rafId = requestAnimationFrame(renderLoop)

    let poseTimer: ReturnType<typeof setTimeout> | undefined
    let retryTimer: ReturnType<typeof setTimeout> | undefined

    async function fetchDynamic(url: string): Promise<Response> {
      const resp = await fetch(url, { signal: controller.signal, cache: "no-store" })
      if (!resp.ok) {
        const err = new Error(`HTTP ${resp.status}`) as Error & { status?: number }
        err.status = resp.status
        throw err
      }
      if (observationId) {
        const hdr = resp.headers.get("X-Trax-Observation-Id")
        if (hdr && hdr !== observationId) throw new Error("Observation changed")
      }
      return resp
    }

    async function fetchAsset(url: string): Promise<Response> {
      const resp = await fetch(url, { signal: controller.signal, cache: "default" })
      if (!resp.ok) {
        const err = new Error(`HTTP ${resp.status}`) as Error & { status?: number }
        err.status = resp.status
        throw err
      }
      return resp
    }

    function applyPoses(poses: SimScenePoses, immediate: boolean) {
      const { geom_ids, pos, quat, alpha } = poses
      for (let i = 0; i < geom_ids.length; i++) {
        const entry = geomMeshes.get(geom_ids[i])
        if (!entry) continue
        const p3 = i * 3
        const q4 = i * 4
        entry.targetPos.set(pos[p3], pos[p3 + 1], pos[p3 + 2])
        entry.targetQuat.set(quat[q4], quat[q4 + 1], quat[q4 + 2], quat[q4 + 3])
        if (immediate || !entry.hasPose) {
          entry.mesh.position.copy(entry.targetPos)
          entry.mesh.quaternion.copy(entry.targetQuat)
          entry.hasPose = true
        }
        const a = alpha[i]
        entry.mesh.visible = a > 0.01
        if (entry.material.opacity !== a) {
          entry.material.opacity = a
          const isTrans = a < 0.99
          if (entry.material.transparent !== isTrans) {
            entry.material.transparent = isTrans
            entry.material.depthWrite = !isTrans
            entry.material.needsUpdate = true
          }
        }
      }
    }

    async function pollPoses(immediate = false) {
      if (disposed || controller.signal.aborted) return
      if (!activeRef.current && !immediate) return
      try {
        const resp = await fetch(base + "api/sim-scene/poses", {
          signal: controller.signal,
          cache: "no-store",
        })
        if (!resp.ok) throw new Error(`Poses ${resp.status}`)
        const poseId = resp.headers.get("X-Trax-Observation-Id")
        if (observationId && poseId && poseId !== observationId) {
          pose = undefined
          return
        }
        const poses = (await resp.json()) as SimScenePoses
        if (disposed) return
        if (poses.scene_hash && manifestHash && poses.scene_hash !== manifestHash) {
          pose = undefined
          return
        }
        pose = manifestBound && poseId === observationId && manifestHash && poses.scene_hash === manifestHash
          ? poses : undefined
        poseTime = performance.now()
        applyPoses(poses, immediate)
      } catch {
        pose = undefined
        // The scene stays available to inspect while labels await the next valid pose.
      } finally {
        if (!disposed && !controller.signal.aborted && activeRef.current) {
          clearTimeout(poseTimer)
          poseTimer = setTimeout(() => void pollPoses(false), 110)
        }
      }
    }

    lifecycleRef.current = {
      setActive(next: boolean) {
        if (disposed) return
        if (!next) {
          if (rafId) {
            cancelAnimationFrame(rafId)
            rafId = 0
          }
          clearTimeout(poseTimer)
          poseTimer = undefined
          return
        }
        const w = Math.max(1, container.clientWidth)
        const h = Math.max(1, container.clientHeight)
        if (w > 2 && h > 2) {
          threeCam.aspect = w / h
          threeCam.updateProjectionMatrix()
          renderer.setSize(w, h, false)
        }
        if (!rafId) rafId = requestAnimationFrame(renderLoop)
        if (sceneReady) {
          clearTimeout(poseTimer)
          void pollPoses(false)
        }
      },
    }

    async function initScene(attempt = 0) {
      try {
        const manifestResp = await fetchDynamic(base + "api/sim-scene/manifest")
        const manifest = (await manifestResp.json()) as SimSceneManifest
        if (disposed) return

        manifestHash = manifest.scene_hash
        manifestBound = Boolean(observationId && manifestResp.headers.get("X-Trax-Observation-Id") === observationId)
        const [lx, ly, lz] = manifest.default_camera.lookat
        defaultLookat.set(lx, ly, lz)
        keyLight.position.set(lx - 1.1, ly - 0.95, lz + 2.0)
        keyLight.target.position.copy(defaultLookat)
        applyMujocoCamera(threeCam, controls, defaultLookat, initialCameraRef.current, true)

        // Build primitive geometry immediately. Mesh assets and surface textures
        // can arrive independently while the same pose stream continues updating.
        function addGeom(desc: SimGeomDesc, geometry: THREE.BufferGeometry) {
          const matDesc = desc.mat_id !== null ? manifest.materials[String(desc.mat_id)] : undefined
          const rgba = matDesc ? matDesc.rgba : desc.rgba
          const [r, g, b, a] = rgba

          const color = new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace)
          const shininess = matDesc?.shininess ?? 0.35
          const reflectance = matDesc?.reflectance ?? 0.0
          const specular = matDesc?.specular ?? 0.25
          const roughness = Math.max(0.18, Math.min(0.92, 1.0 - shininess * 0.6 - reflectance * 0.25))
          const metalness = Math.min(0.75, reflectance * 0.65 + (specular > 0.45 ? 0.22 : 0))

          const isFlatOverlay =
            (desc.type === "box" && desc.size[2] <= 0.002) ||
            (desc.type === "cylinder" && desc.size[1] <= 0.002)

          const material = new THREE.MeshStandardMaterial({
            color,
            roughness,
            metalness,
            transparent: a < 0.99,
            opacity: a,
            depthWrite: a >= 0.99,
            polygonOffset: isFlatOverlay,
            polygonOffsetFactor: isFlatOverlay ? -2 : 0,
            polygonOffsetUnits: isFlatOverlay ? -2 : 0,
          })
          ownedMaterials.push(material)

          const mesh = new THREE.Mesh(geometry, material)
          mesh.name = desc.name
          const isStaticBackdrop = desc.type === "plane" || desc.name === "back_wall" || desc.name === "floor"
          mesh.castShadow = !isStaticBackdrop && !isFlatOverlay && a >= 0.95
          mesh.receiveShadow = !isFlatOverlay
          mesh.visible = false
          scene.add(mesh)

          geomMeshes.set(desc.id, {
            mesh,
            material,
            targetPos: new THREE.Vector3(),
            targetQuat: new THREE.Quaternion(),
            hasPose: false,
          })
        }

        for (const desc of manifest.geoms.filter(g => g.type !== "mesh")) {
          const geometry = buildPrimitiveGeometry(desc)
          ownedGeometries.push(geometry)
          addGeom(desc, geometry)
        }
        await pollPoses(true)
        if (disposed) return
        sceneReady = true
        setStatus("detailing")

        const meshes = Object.values(manifest.meshes).map(async meta => {
          const cacheKey = `${manifest.scene_hash}:${meta.id}:${meta.etag}`
          let buf = meshBufferCache.get(cacheKey)
          if (!buf) {
            const resp = await fetchAsset(`${base}api/sim-scene/mesh/${meta.id}?s=${manifest.scene_hash}&v=${meta.etag}`)
            buf = await resp.arrayBuffer()
            meshBufferCache.set(cacheKey, buf)
          }
          if (disposed) return
          const geometry = parseTxsmMesh(buf)
          if (!geometry) throw new Error("Invalid simulator mesh")
          ownedGeometries.push(geometry)
          for (const desc of manifest.geoms.filter(g => g.type === "mesh" && g.mesh_id === meta.id)) {
            addGeom(desc, geometry)
          }
        })
        const loadedTextures = new Map<number, THREE.Texture>()
        const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy())
        const textures = Object.values(manifest.textures).map(async texMeta => {
          try {
            const resp = await fetchAsset(
              `${base}api/sim-scene/tex/${texMeta.id}?s=${manifest.scene_hash}&v=${texMeta.etag}`
            )
            const blob = await resp.blob()
            if (disposed) return
            const bitmap = await createImageBitmap(blob)
            if (disposed) {
              bitmap.close()
              return
            }
            const tex = new THREE.Texture(bitmap)
            tex.colorSpace = THREE.SRGBColorSpace
            tex.wrapS = THREE.RepeatWrapping
            tex.wrapT = THREE.RepeatWrapping
            tex.anisotropy = maxAniso
            tex.needsUpdate = true
            ownedTextures.push(tex)
            loadedTextures.set(texMeta.id, tex)
          } catch {
            // Solid manifest colors remain available for unavailable textures.
          }
        })
        await Promise.all([...meshes, ...textures])
        if (disposed) return
        for (const desc of manifest.geoms) {
          const entry = geomMeshes.get(desc.id)
          const mat = desc.mat_id !== null && manifest.materials[String(desc.mat_id)]
          if (!entry || !mat || mat.tex_id === null) continue
          const original = loadedTextures.get(mat.tex_id)
          if (!original) continue
          let texture = original
          if (mat.tex_repeat[0] !== 1 || mat.tex_repeat[1] !== 1) {
            texture = original.clone()
            texture.repeat.set(...mat.tex_repeat)
            texture.needsUpdate = true
            ownedTextures.push(texture)
          }
          entry.material.map = texture
          entry.material.needsUpdate = true
        }
        setStatus("ready")
      } catch (err) {
        if (disposed || controller.signal.aborted) return
        const httpStatus = (err as { status?: number } | null)?.status
        const permanentUnsupported = httpStatus === 404 || httpStatus === 501
        if (!sceneReady && !permanentUnsupported && attempt < 3) {
          retryTimer = setTimeout(() => {
            if (!disposed) void initScene(attempt + 1)
          }, 400 * (attempt + 1))
          return
        }
        onFallbackRef.current()
      }
    }

    void initScene(0)

    return () => {
      disposed = true
      lifecycleRef.current = null
      controlsApiRef.current = null
      controller.abort()
      clearTimeout(poseTimer)
      clearTimeout(retryTimer)
      cancelAnimationFrame(rafId)
      resizeObserver.disconnect()
      labels.dispose()
      controls.dispose()
      for (const g of ownedGeometries) g.dispose()
      for (const m of ownedMaterials) m.dispose()
      for (const t of ownedTextures) t.dispose()
      renderer.dispose()
    }
  }, [observationId])

  return (
    <div
      tabIndex={0}
      aria-label="Simulator observer viewport"
      className="relative flex h-72 w-full touch-none cursor-grab items-center justify-center overflow-hidden rounded-lg bg-[#1c2331] outline-none focus-visible:ring-2 focus-visible:ring-ring active:cursor-grabbing select-none min-[960px]:h-full min-[960px]:min-h-0"
      title="Drag to orbit · Right-drag or Shift-drag to pan · Scroll to zoom"
      onKeyDown={(e) => {
        if (e.target !== e.currentTarget) return
        if (e.key === "ArrowLeft") {
          e.preventDefault()
          setCamera((c) => {
            const next = { ...c, azimuth: wrapAzimuth(c.azimuth - 5) }
            controlsApiRef.current?.applyCamera(next, false)
            setReadout(next)
            return next
          })
        } else if (e.key === "ArrowRight") {
          e.preventDefault()
          setCamera((c) => {
            const next = { ...c, azimuth: wrapAzimuth(c.azimuth + 5) }
            controlsApiRef.current?.applyCamera(next, false)
            setReadout(next)
            return next
          })
        } else if (e.key === "ArrowUp") {
          e.preventDefault()
          setCamera((c) => {
            const next = { ...c, elevation: Math.min(0, c.elevation + 3) }
            controlsApiRef.current?.applyCamera(next, false)
            setReadout(next)
            return next
          })
        } else if (e.key === "ArrowDown") {
          e.preventDefault()
          setCamera((c) => {
            const next = { ...c, elevation: Math.max(-89, c.elevation - 3) }
            controlsApiRef.current?.applyCamera(next, false)
            setReadout(next)
            return next
          })
        } else if (e.key === "+" || e.key === "=") {
          e.preventDefault()
          setCamera((c) => {
            const next = { ...c, distance: Math.round(Math.max(0.25, c.distance - 0.08) * 100) / 100 }
            controlsApiRef.current?.applyCamera(next, false)
            setReadout(next)
            return next
          })
        } else if (e.key === "-") {
          e.preventDefault()
          setCamera((c) => {
            const next = { ...c, distance: Math.round(Math.min(4, c.distance + 0.08) * 100) / 100 }
            controlsApiRef.current?.applyCamera(next, false)
            setReadout(next)
            return next
          })
        } else if (e.key === "0") {
          e.preventDefault()
          const reset = { azimuth: 60, elevation: -24, distance: 1.25 }
          setCamera(reset)
          controlsApiRef.current?.applyCamera(reset, true)
          setReadout(reset)
        }
      }}
    >
      <div ref={mountRef} className="h-full w-full" />
      <div ref={labelLayer} className="pointer-events-none absolute inset-0 overflow-hidden" aria-label="Simulator object observations" role="group" />
      {status === "detailing" && <span role="status" className="pointer-events-none absolute inset-x-0 top-12 mx-auto w-fit rounded bg-card/90 px-2 py-0.5 text-xs">Loading scene geometry and textures…</span>}
      {status !== "loading" && <Button type="button" size="xs" variant="outline"
        aria-pressed={showLabels} onClick={() => setShowLabels(value => !value)}
        className={"absolute right-2 bg-card/90 " + (showControls ? "top-12" : "bottom-1.5")} title="Show simulator observations on matching scene frames">
        Object labels
      </Button>}
      {status === "loading" && (
        <LoadingState media label="Loading 3D scene"
          className="pointer-events-none absolute inset-0 flex items-center justify-center bg-[#1c2331]/80 text-xs text-slate-300"
        />
      )}
      {!showControls && (
        <div className="pointer-events-none absolute bottom-1.5 left-1.5 rounded bg-card/80 px-1.5 py-0.5 font-mono text-2xs tabular-nums text-foreground backdrop-blur-xs">
          3D · {readout.azimuth}° · {readout.elevation}° · {readout.distance.toFixed(2)}m
        </div>
      )}
      {showControls && (
        <div
          className="absolute inset-x-2 bottom-2 z-10 rounded-lg border bg-card/95 p-2 shadow-md backdrop-blur-sm"
          onPointerDown={(e) => e.stopPropagation()}
          onWheel={(e) => e.stopPropagation()}
        >
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-foreground">Observer viewpoint (3D WebGL)</span>
            <div className="flex items-center gap-1">
              {onSwitchToRaster && (
                <Button
                  type="button"
                  size="xs"
                  variant="ghost"
                  className="h-5 px-1.5 text-2xs text-muted-foreground"
                  onClick={onSwitchToRaster}
                >
                  Use EGL render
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
                  onChange={(event) => {
                    const val = Number(event.target.value)
                    const next = { ...readout, [key]: val }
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
