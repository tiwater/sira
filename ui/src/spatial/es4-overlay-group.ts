/** Three.js scene-graph overlay rendering EvidenceScene v4 Pillars 1-5 + Robot Kinematics + ESTM Surfaces. */
import * as THREE from "three"
import type { UnifiedSpatialState } from "../lib/api"
import { decodeEstmSurface, parseStlGeometry } from "./mesh-codecs"

export interface SpatialLayerVisibility {
  entities: boolean
  clearance: boolean
  tracking: boolean
  surfaces: boolean
  kinematics: boolean
}

const VISIBILITY_COLORS: Record<string, number> = {
  verified: 0x2dd4bf,
  partial: 0x38bdf8,
  held: 0xa78bfa,
  occluded: 0xf59e0b,
  out_of_fov: 0x94a3b8,
  unknown: 0xf59e0b,
}

const stlCache = new Map<string, Promise<THREE.BufferGeometry | null>>()

function loadCachedStl(url: string): Promise<THREE.BufferGeometry | null> {
  const existing = stlCache.get(url)
  if (existing) return existing
  const p = fetch(url, { cache: "force-cache" })
    .then((r) => (r.ok ? r.arrayBuffer() : null))
    .then((buf) => (buf ? parseStlGeometry(buf) : null))
    .catch(() => null)
  stlCache.set(url, p)
  return p
}

export class Es4SpatialOverlay {
  readonly root = new THREE.Group()
  private entitiesGroup = new THREE.Group()
  private clearanceGroup = new THREE.Group()
  private trackingGroup = new THREE.Group()
  private surfacesGroup = new THREE.Group()
  private kinematicsGroup = new THREE.Group()
  private robotMeshes = new Map<string, THREE.Mesh>()
  private loadedSurfaceRev = new Map<string, number>()

  constructor(private apiBase: string) {
    this.root.name = "es4_spatial_overlay"
    this.root.add(
      this.surfacesGroup,
      this.kinematicsGroup,
      this.entitiesGroup,
      this.clearanceGroup,
      this.trackingGroup
    )
  }

  setLayerVisibility(vis: SpatialLayerVisibility) {
    this.entitiesGroup.visible = vis.entities
    this.clearanceGroup.visible = vis.clearance
    this.trackingGroup.visible = vis.tracking
    this.surfacesGroup.visible = vis.surfaces
    this.kinematicsGroup.visible = vis.kinematics
  }

  private clearDynamicGroup(group: THREE.Group) {
    for (const child of [...group.children]) {
      group.remove(child)
      child.traverse((obj) => {
        const mesh = obj as THREE.Mesh
        if (mesh.geometry) mesh.geometry.dispose()
        if (Array.isArray(mesh.material)) mesh.material.forEach((m) => m.dispose())
        else if (mesh.material) mesh.material.dispose()
      })
    }
  }

  update(state: UnifiedSpatialState | undefined) {
    this.clearDynamicGroup(this.entitiesGroup)
    this.clearDynamicGroup(this.clearanceGroup)
    this.clearDynamicGroup(this.trackingGroup)
    if (!state) return

    this.updateKinematics(state)
    if (!state.es4) return
    this.updateEstmSurfaces(state)
    this.buildPillar1EntityGraph(state)
    this.buildPillar2And3ClearanceMating(state)
    this.buildPillar4Tracking(state)
  }

  private updateKinematics(state: UnifiedSpatialState) {
    const meshes = state.kinematics?.meshes
    if (!state.kinematics?.available || !meshes?.length) return
    const seen = new Set<string>()
    for (let idx = 0; idx < meshes.length; idx++) {
      const m = meshes[idx]
      const key = `${idx}:${m.asset_path}`
      seen.add(key)
      let meshObj = this.robotMeshes.get(key)
      if (!meshObj) {
        const placeholder = new THREE.BufferGeometry()
        const rgba = m.rgba ?? [0.78, 0.82, 0.88, 1]
        const mat = new THREE.MeshStandardMaterial({
          color: new THREE.Color(rgba[0], rgba[1], rgba[2]),
          roughness: 0.42,
          metalness: 0.25,
          transparent: rgba[3] < 0.99,
          opacity: rgba[3],
        })
        meshObj = new THREE.Mesh(placeholder, mat)
        meshObj.matrixAutoUpdate = false
        meshObj.visible = false
        this.kinematicsGroup.add(meshObj)
        this.robotMeshes.set(key, meshObj)
        const target = meshObj
        const assetUrl = `${this.apiBase}evidencescene/v1/robot/assets/${m.asset_path.replace(/^\/+/, "")}`
        void loadCachedStl(assetUrl).then((geom) => {
          if (!geom) return
          target.geometry.dispose()
          target.geometry = geom
          target.visible = true
        })
      }
      const rows = m.world_from_mesh_4x4
      if (Array.isArray(rows) && rows.length === 4) {
        meshObj.matrix.set(
          rows[0][0], rows[0][1], rows[0][2], rows[0][3],
          rows[1][0], rows[1][1], rows[1][2], rows[1][3],
          rows[2][0], rows[2][1], rows[2][2], rows[2][3],
          0, 0, 0, 1
        )
        meshObj.matrixWorldNeedsUpdate = true
      }
    }
    for (const [k, obj] of this.robotMeshes) {
      if (!seen.has(k)) obj.visible = false
    }
  }

  private updateEstmSurfaces(state: UnifiedSpatialState) {
    const rev = state.cursor?.revision ?? 0
    for (const [owner, info] of Object.entries(state.es4.surfaces ?? {})) {
      if (!info?.ready || this.loadedSurfaceRev.get(owner) === rev) continue
      this.loadedSurfaceRev.set(owner, rev)
      void fetch(`${this.apiBase}evidencescene/v1/surfaces/${encodeURIComponent(owner)}.estm`, { cache: "no-store" })
        .then((r) => (r.ok ? r.arrayBuffer() : null))
        .then((buf) => (buf ? decodeEstmSurface(buf) : null))
        .then((geom) => {
          if (!geom) return
          const old = this.surfacesGroup.getObjectByName(`estm:${owner}`) as THREE.Mesh | undefined
          if (old) {
            this.surfacesGroup.remove(old)
            old.geometry.dispose()
            ;(old.material as THREE.Material).dispose()
          }
          const mat = new THREE.MeshStandardMaterial({
            vertexColors: true,
            roughness: 0.78,
            metalness: 0.05,
            side: THREE.DoubleSide,
            polygonOffset: true,
            polygonOffsetFactor: -1,
            polygonOffsetUnits: -1,
          })
          const mesh = new THREE.Mesh(geom, mat)
          mesh.name = `estm:${owner}`
          this.surfacesGroup.add(mesh)
        })
        .catch(() => {})
    }
  }

  private buildPillar1EntityGraph(state: UnifiedSpatialState) {
    const centers = new Map<string, THREE.Vector3>()
    for (const [eid, ent] of Object.entries(state.es4.entities_3d ?? {})) {
      const obb = ent?.obb
      if (!obb?.center_xyz_m || !obb?.extents_xyz_m) continue
      const [cx, cy, cz] = obb.center_xyz_m
      const [ex, ey, ez] = obb.extents_xyz_m
      if (![cx, cy, cz, ex, ey, ez].every(Number.isFinite)) continue
      const center = new THREE.Vector3(cx, cy, cz)
      centers.set(eid, center)

      const colorHex = VISIBILITY_COLORS[ent.visibility] ?? 0x2dd4bf
      const isOccluded = ent.visibility === "occluded" || ent.visibility === "out_of_fov" || ent.visibility === "unknown"
      const boxGeom = new THREE.BoxGeometry(Math.max(0.012, ex), Math.max(0.012, ey), Math.max(0.012, ez))
      const edgesGeom = new THREE.EdgesGeometry(boxGeom)
      boxGeom.dispose()

      const lineMat = isOccluded
        ? new THREE.LineDashedMaterial({ color: colorHex, dashSize: 0.018, gapSize: 0.012 })
        : new THREE.LineBasicMaterial({ color: colorHex })
      const wire = new THREE.LineSegments(edgesGeom, lineMat)
      if (isOccluded) wire.computeLineDistances()
      wire.position.copy(center)
      if (Array.isArray(obb.rotation_3x3) && obb.rotation_3x3.length === 3) {
        const r = obb.rotation_3x3
        const m4 = new THREE.Matrix4().set(
          r[0][0], r[0][1], r[0][2], 0,
          r[1][0], r[1][1], r[1][2], 0,
          r[2][0], r[2][1], r[2][2], 0,
          0, 0, 0, 1
        )
        wire.quaternion.setFromRotationMatrix(m4)
      }
      this.entitiesGroup.add(wire)
    }

    // Fallback spheres when only 3D centroids are present without volumetric OBBs
    if (centers.size === 0) {
      for (const item of state.es4.fallback_entities ?? []) {
        const xyz = item.world_m ?? item.center_world_m
        if (!Array.isArray(xyz) || xyz.length < 3 || !xyz.slice(0, 3).every(Number.isFinite)) continue
        const geom = new THREE.SphereGeometry(0.024, 16, 12)
        const mat = new THREE.MeshStandardMaterial({
          color: item.observable_ambiguous ? 0xf59e0b : item.grasped ? 0xa78bfa : 0x2dd4bf,
          transparent: true,
          opacity: 0.78,
        })
        const s = new THREE.Mesh(geom, mat)
        s.position.set(xyz[0], xyz[1], xyz[2])
        this.entitiesGroup.add(s)
      }
    }

    // Physical relation edges (`supported_by`, `contained_in`, `adjacent_contact`)
    for (const edge of state.es4.relation_edges ?? []) {
      const a = centers.get(edge.subject_id)
      const b = centers.get(edge.object_id)
      if (!a || !b) continue
      const g = new THREE.BufferGeometry().setFromPoints([a, b])
      const col = edge.relation === "contained_in" ? 0xa78bfa : edge.relation === "supported_by" ? 0x38bdf8 : 0xfbbf24
      this.entitiesGroup.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: col })))
    }
  }

  private buildPillar2And3ClearanceMating(state: UnifiedSpatialState) {
    const cl = state.es4.latest_clearance
    if (cl?.first_blocking_xyz_m && cl.first_blocking_xyz_m.every(Number.isFinite)) {
      const col = cl.decision === "blocked" ? 0xef4444 : cl.decision === "unknown" ? 0xf59e0b : 0x22c55e
      const g = new THREE.SphereGeometry(0.026, 16, 12)
      const m = new THREE.MeshBasicMaterial({ color: col, wireframe: true })
      const marker = new THREE.Mesh(g, m)
      marker.position.set(...cl.first_blocking_xyz_m)
      this.clearanceGroup.add(marker)
    }
    const hintPt = cl?.reobservation_hint?.recommended_viewpoint_xyz_m
    if (hintPt && hintPt.every(Number.isFinite)) {
      const g = new THREE.OctahedronGeometry(0.022)
      const m = new THREE.MeshBasicMaterial({ color: 0xf59e0b, wireframe: true })
      const beacon = new THREE.Mesh(g, m)
      beacon.position.set(...hintPt)
      this.clearanceGroup.add(beacon)
    }
    const feat = state.es4.latest_precision_mating?.feature
    if (feat?.center_xyz_m && feat?.axis_unit_xyz) {
      const c = new THREE.Vector3(...feat.center_xyz_m)
      const dir = new THREE.Vector3(...feat.axis_unit_xyz).normalize()
      this.clearanceGroup.add(new THREE.ArrowHelper(dir, c, 0.08, 0x38bdf8, 0.018, 0.01))
    }
    const contact = state.es4.latest_contact_verdict
    if (contact?.contact_point_xyz_m) {
      const pt = new THREE.Vector3(...contact.contact_point_xyz_m)
      const col = contact.consistent === false ? 0xef4444 : 0x22c55e
      if (contact.push_direction_xyz) {
        const dir = new THREE.Vector3(...contact.push_direction_xyz).normalize()
        this.clearanceGroup.add(new THREE.ArrowHelper(dir, pt, 0.075, col, 0.018, 0.01))
      }
    }
  }

  private buildPillar4Tracking(state: UnifiedSpatialState) {
    for (const track of Object.values(state.es4.tracks_4d ?? {})) {
      const pts = (track.samples ?? [])
        .map((s) => s.centroid_xyz_m)
        .filter((p): p is [number, number, number] => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite))
        .map((p) => new THREE.Vector3(p[0], p[1], p[2]))
      if (pts.length >= 2) {
        const g = new THREE.BufferGeometry().setFromPoints(pts)
        const m = new THREE.LineBasicMaterial({ color: track.is_settling ? 0xf59e0b : 0x2dd4bf })
        this.trackingGroup.add(new THREE.Line(g, m))
      }
      const last = pts[pts.length - 1]
      const vel = track.current_velocity_xyz_mps
      if (last && vel && vel.every(Number.isFinite)) {
        const speed = Math.hypot(vel[0], vel[1], vel[2])
        if (speed > 0.008) {
          const dir = new THREE.Vector3(vel[0], vel[1], vel[2]).normalize()
          this.trackingGroup.add(new THREE.ArrowHelper(dir, last, Math.min(0.18, speed * 0.5), 0x38bdf8, 0.015, 0.008))
        }
      }
    }
  }

  dispose() {
    this.clearDynamicGroup(this.entitiesGroup)
    this.clearDynamicGroup(this.clearanceGroup)
    this.clearDynamicGroup(this.trackingGroup)
    this.clearDynamicGroup(this.surfacesGroup)
    this.clearDynamicGroup(this.kinematicsGroup)
    this.robotMeshes.clear()
  }
}
