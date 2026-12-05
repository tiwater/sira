import * as THREE from "three"
import { normalizeSceneObjects, type SceneObject } from "./scene-map"

export interface SimObjectObservation {
  step_seq?: number
  status?: string
  frame_id?: string
  evidence_source?: string
  objects?: SceneObject[] | Record<string, unknown>
}

// Perception supplies identity and the world anchor. Only an explicit simulator
// geometry binding can receive an edge highlight. Camera images use a different frame.
export class SimObjectLabels {
  private labels = new Map<string, HTMLSpanElement>()
  private outlines = new Map<THREE.Mesh, THREE.Mesh>()
  private material = new THREE.MeshBasicMaterial({ color: 0x72f1eb, side: THREE.BackSide, depthWrite: false, toneMapped: false })
  private point = new THREE.Vector3()

  constructor(private layer: HTMLElement) {}

  update(observation: SimObjectObservation | undefined, camera: THREE.PerspectiveCamera,
    size: THREE.Vector2, meshes: Map<number, {mesh: THREE.Mesh}>) {
    const visible = new Set<string>()
    const highlighted = new Set<THREE.Mesh>()
    const rows: {x: number; y: number; width: number}[] = []
    for (const item of normalizeSceneObjects(observation?.objects)) {
      const xyz = item.world_m
      if (!item.id || !Array.isArray(xyz) || xyz.length !== 3 || !xyz.every(Number.isFinite)) continue
      const p = this.point.set(xyz[0], xyz[1], xyz[2]).project(camera)
      if (![p.x, p.y, p.z].every(v => Number.isFinite(v) && Math.abs(v) < 1)) continue
      if (visible.has(item.id)) continue
      visible.add(item.id)
      for (const id of item.geom_ids ?? []) {
        const mesh = meshes.get(id)?.mesh
        if (!mesh?.visible) continue
        highlighted.add(mesh)
        let outline = this.outlines.get(mesh)
        if (!outline) {
          outline = new THREE.Mesh(mesh.geometry, this.material)
          outline.scale.setScalar(1.075)
          outline.renderOrder = 1
          mesh.add(outline)
          this.outlines.set(mesh, outline)
        }
        outline.visible = true
      }
      let label = this.labels.get(item.id)
      if (!label) {
        label = document.createElement("span")
        label.className = "sim-object-label"
        this.layer.append(label)
        this.labels.set(item.id, label)
      }
      const caption = [item.id, item.grasped === true && "held", item.observable_ambiguous === true && "ambiguous"]
        .filter(Boolean).join(" · ")
      if (label.textContent !== caption) label.textContent = caption
      const x = Math.round((1 + p.x) * size.x / 2)
      const y = Math.round((1 - p.y) * size.y / 2)
      const width = label.offsetWidth
      const left = Math.max(2, Math.min(size.x - width - 2, x - width / 2))
      let top = Math.max(2, y - 36)
      while (rows.some(r => Math.abs(r.y - top) < 21 && left < r.x + r.width + 3 && left + width + 3 > r.x)) {
        top += 22
      }
      label.hidden = top + 21 > size.y
      if (label.hidden) continue
      rows.push({x: left, y: top, width})
      label.style.transform = `translate(${left}px,${top}px)`
      label.style.setProperty("--anchor-x", `${x - left}px`)
      label.style.setProperty("--anchor-y", `${y - top}px`)
    }
    for (const [id, label] of this.labels) {
      if (!visible.has(id)) {
        label.remove()
        this.labels.delete(id)
      }
    }
    for (const [mesh, outline] of this.outlines) outline.visible = highlighted.has(mesh)
  }

  dispose() {
    this.layer.replaceChildren()
    for (const [mesh, outline] of this.outlines) mesh.remove(outline)
    this.material.dispose()
  }
}
