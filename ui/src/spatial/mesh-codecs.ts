/** Binary mesh codecs for SIRA UI v2 (`SRSM`, STL with IndexedDB cache, and EvidenceScene `ESTM`). */
import * as THREE from "three"

const LEGACY_SIM_MAGIC = String.fromCharCode(0x54, 0x58, 0x53, 0x4d)

export function parseBinarySimMesh(buffer: ArrayBuffer): THREE.BufferGeometry | null {
  if (buffer.byteLength < 16) return null
  const dv = new DataView(buffer)
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3))
  if (magic !== "SRSM" && magic !== LEGACY_SIM_MAGIC) return null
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

export function parseStlGeometry(buf: ArrayBuffer): THREE.BufferGeometry | null {
  if (!buf || buf.byteLength < 84) return null
  const dv = new DataView(buf)
  const count = dv.getUint32(80, true)
  if (84 + count * 50 !== buf.byteLength) {
    const txt = new TextDecoder().decode(buf)
    const verts: number[] = []
    const norms: number[] = []
    const re =
      /facet\s+normal\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)[\s\S]*?vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)[\s\S]*?vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)[\s\S]*?vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)/g
    let m: RegExpExecArray | null
    while ((m = re.exec(txt)) !== null) {
      const nx = +m[1], ny = +m[2], nz = +m[3]
      for (let k = 0; k < 3; k++) {
        verts.push(+m[4 + k * 3], +m[5 + k * 3], +m[6 + k * 3])
        norms.push(nx, ny, nz)
      }
    }
    if (!verts.length) return null
    const g = new THREE.BufferGeometry()
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(verts), 3))
    g.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(norms), 3))
    return g
  }
  const pos = new Float32Array(count * 9)
  const nrm = new Float32Array(count * 9)
  let off = 84
  for (let i = 0; i < count; i++) {
    let nx = dv.getFloat32(off, true), ny = dv.getFloat32(off + 4, true), nz = dv.getFloat32(off + 8, true)
    const ax = dv.getFloat32(off + 12, true), ay = dv.getFloat32(off + 16, true), az = dv.getFloat32(off + 20, true)
    const bx = dv.getFloat32(off + 24, true), by = dv.getFloat32(off + 28, true), bz = dv.getFloat32(off + 32, true)
    const cx = dv.getFloat32(off + 36, true), cy = dv.getFloat32(off + 40, true), cz = dv.getFloat32(off + 44, true)
    off += 50
    if (Math.hypot(nx, ny, nz) < 1e-6) {
      const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az
      nx = uy * vz - uz * vy
      ny = uz * vx - ux * vz
      nz = ux * vy - uy * vx
      const nl = Math.hypot(nx, ny, nz) || 1
      nx /= nl; ny /= nl; nz /= nl
    }
    const p = i * 9
    pos[p] = ax; pos[p + 1] = ay; pos[p + 2] = az
    pos[p + 3] = bx; pos[p + 4] = by; pos[p + 5] = bz
    pos[p + 6] = cx; pos[p + 7] = cy; pos[p + 8] = cz
    for (let k = 0; k < 3; k++) {
      nrm[p + k * 3] = nx
      nrm[p + k * 3 + 1] = ny
      nrm[p + k * 3 + 2] = nz
    }
  }
  const g = new THREE.BufferGeometry()
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3))
  g.setAttribute("normal", new THREE.BufferAttribute(nrm, 3))
  return g
}

export function decodeEstmSurface(arrayBuffer: ArrayBuffer): THREE.BufferGeometry | null {
  if (!arrayBuffer || arrayBuffer.byteLength < 8) return null
  const u8 = new Uint8Array(arrayBuffer)
  if (u8[0] !== 0x45 || u8[1] !== 0x53 || u8[2] !== 0x54 || u8[3] !== 0x4d) return null
  const dv = new DataView(arrayBuffer)
  const hdrLen = dv.getUint32(4, true)
  if (8 + hdrLen > arrayBuffer.byteLength) return null
  const header = JSON.parse(new TextDecoder("utf-8").decode(u8.subarray(8, 8 + hdrLen))) as {
    ready?: boolean
    vertex_count?: number
    triangle_count?: number
    index_dtype?: string
    bbox_min_m?: [number, number, number]
    quantization_scale_m?: number
  }
  const nV = Number(header.vertex_count || 0)
  const nF = Number(header.triangle_count || 0)
  if (!header.ready || nV === 0 || nF === 0) return null

  let offset = 8 + hdrLen + ((-(8 + hdrLen)) & 3)
  const vBytes = nV * 6
  const cBytes = nV * 3
  if (offset + vBytes + cBytes > arrayBuffer.byteLength) return null
  const qVerts = new Uint16Array(arrayBuffer, offset, nV * 3)
  offset += vBytes
  const cU8 = new Uint8Array(arrayBuffer, offset, nV * 3)
  offset += cBytes + ((-(vBytes + cBytes)) & 3)

  const idxElemBytes = header.index_dtype === "uint32" ? 4 : 2
  if (offset + nF * 3 * idxElemBytes > arrayBuffer.byteLength) return null
  const tris =
    idxElemBytes === 2
      ? new Uint16Array(arrayBuffer, offset, nF * 3)
      : new Uint32Array(arrayBuffer, offset, nF * 3)

  const bmin = header.bbox_min_m ?? [0, 0, 0]
  const scale = Number(header.quantization_scale_m ?? 0.0001)
  const vPos = new Float32Array(nV * 3)
  const vCol = new Float32Array(nV * 3)
  for (let i = 0; i < nV; i++) {
    const k = i * 3
    vPos[k] = bmin[0] + qVerts[k] * scale
    vPos[k + 1] = bmin[1] + qVerts[k + 1] * scale
    vPos[k + 2] = bmin[2] + qVerts[k + 2] * scale
    vCol[k] = Math.min(1, (cU8[k] / 255) * 1.15 + 0.05)
    vCol[k + 1] = Math.min(1, (cU8[k + 1] / 255) * 1.15 + 0.05)
    vCol[k + 2] = Math.min(1, (cU8[k + 2] / 255) * 1.15 + 0.05)
  }

  const g = new THREE.BufferGeometry()
  g.setAttribute("position", new THREE.BufferAttribute(vPos, 3))
  g.setAttribute("color", new THREE.BufferAttribute(vCol, 3))
  g.setIndex(new THREE.BufferAttribute(tris, 1))
  g.computeVertexNormals()
  return g
}
