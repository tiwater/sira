/** Shared geometry, camera, and manifest types for the Three.js Sim Observer layer. */
import * as THREE from "three"
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js"
import type { SimObjectObservation } from "../components/sim-object-labels"

export type ObserverCamera = { azimuth: number; elevation: number; distance: number }

export const observerControls = [
  { key: "azimuth", label: "Orbit", min: -180, max: 180, step: 1, unit: "°" },
  { key: "elevation", label: "Elevation", min: -89, max: 0, step: 1, unit: "°" },
  { key: "distance", label: "Distance", min: 0.25, max: 4, step: 0.05, unit: "m" },
] as const

export interface SimGeomDesc {
  id: number
  name: string
  type: "plane" | "box" | "sphere" | "capsule" | "cylinder" | "ellipsoid" | "mesh"
  size: [number, number, number]
  mat_id: number | null
  rgba: [number, number, number, number]
  mesh_id: number | null
}

export interface SimMaterialDesc {
  id: number
  rgba: [number, number, number, number]
  specular: number
  shininess: number
  reflectance: number
  tex_id: number | null
  tex_repeat: [number, number]
}

export interface SimSceneManifest {
  scene_hash: string
  default_camera: { lookat: [number, number, number]; azimuth?: number; elevation?: number; distance?: number }
  geoms: SimGeomDesc[]
  materials?: Record<string, SimMaterialDesc>
  meshes: Record<string, { id: number; etag: string }>
  textures: Record<string, { id: number; etag: string }>
}

export interface SimScenePoses {
  object_observation?: SimObjectObservation
  scene_hash: string
  step_seq: number
  geom_ids: number[]
  pos: number[]
  quat: number[]
  alpha?: number[]
}

export const meshBufferCache = new Map<string, ArrayBuffer>()

export function wrapAzimuth(deg: number) {
  const w = ((((deg + 180) % 360) + 360) % 360) - 180
  return w === -180 && deg > 0 ? 180 : Math.round(w)
}

export function buildPrimitiveGeometry(desc: SimGeomDesc): THREE.BufferGeometry {
  const [sx, sy, sz] = desc.size
  switch (desc.type) {
    case "plane":
      return new THREE.PlaneGeometry(sx > 0 ? sx * 2 : 10, sy > 0 ? sy * 2 : 10)
    case "box":
      return new THREE.BoxGeometry(sx * 2, sy * 2, sz * 2)
    case "sphere":
      return new THREE.SphereGeometry(sx, 24, 18)
    case "ellipsoid": {
      const g = new THREE.SphereGeometry(1, 24, 18)
      g.scale(sx, sy, sz)
      return g
    }
    case "cylinder": {
      const g = new THREE.CylinderGeometry(sx, sx, sy * 2, 30)
      g.rotateX(Math.PI / 2)
      return g
    }
    case "capsule": {
      const g = new THREE.CapsuleGeometry(sx, sy * 2, 10, 20)
      g.rotateX(Math.PI / 2)
      return g
    }
    default:
      return new THREE.BoxGeometry(0.04, 0.04, 0.04)
  }
}

export function applyMujocoCamera(
  cam: THREE.PerspectiveCamera,
  controls: OrbitControls,
  lookat: THREE.Vector3,
  view: ObserverCamera,
  resetTarget: boolean
) {
  if (resetTarget) controls.target.copy(lookat)
  const az = THREE.MathUtils.degToRad(view.azimuth)
  const el = THREE.MathUtils.degToRad(view.elevation)
  const cosEl = Math.cos(el)
  cam.position.set(
    controls.target.x - view.distance * cosEl * Math.cos(az),
    controls.target.y - view.distance * cosEl * Math.sin(az),
    controls.target.z - view.distance * Math.sin(el)
  )
  cam.up.set(0, 0, 1)
  controls.update()
}
