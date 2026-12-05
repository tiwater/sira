/* EvidenceScene v3 Human Visual Interface (Standalone & Embeddable 3D Renderer).
 *
 * Architectural guarantees:
 *   1. Consumes the EXACT same committed `SceneCursor` as the Machine Spatial API
 *      (`/v1/snapshot` + compact binary `/v1/surfaces/<owner>.estm`).
 *   2. Renders authoritative 4x4 robot visual mesh transforms directly from
 *      `/v1/robot/kinematics` — ZERO URDF XML parsing, ZERO Euler RPY conversion,
 *      ZERO duplicated frontend FK solver.
 *   3. Interactive surface target selection commits directly to `POST /v1/select_surface`
 *      on the shared `SceneStore` and notifies any embedding host via `postMessage`.
 */
(function () {
  const MESH_GRACE_MS = 6000;
  'use strict';

  // The bundled page and the historical viewer route share the same data proxy.
  const SERVICE_BASE = window.location.pathname.replace('/static/viewer.html', '/evidencescene/viewer').replace(/\/viewer\/?$/, '').replace(/\/$/, '');
  const apiUrl = (rel) => `${SERVICE_BASE}/${rel.replace(/^\/+/, '')}`;

  // ---- Compact 4x4 Column-Major Math ----
  function mat4Identity() { return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]); }
  function mat4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      const b0 = b[c*4], b1 = b[c*4+1], b2 = b[c*4+2], b3 = b[c*4+3];
      o[c*4]   = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
      o[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
      o[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
      o[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
    }
    return o;
  }
  function mat4FromRowMajor(rows, originOffset) {
    const ox = originOffset ? originOffset[0] : 0;
    const oy = originOffset ? originOffset[1] : 0;
    const oz = originOffset ? originOffset[2] : 0;
    return new Float32Array([
      rows[0][0], rows[1][0], rows[2][0], 0,
      rows[0][1], rows[1][1], rows[2][1], 0,
      rows[0][2], rows[1][2], rows[2][2], 0,
      rows[0][3] - ox, rows[1][3] - oy, rows[2][3] - oz, 1,
    ]);
  }
  function mat4Perspective(fovy, aspect, near, far) {
    const f = 1.0 / Math.tan(fovy * 0.5), nf = 1.0 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  }
  function mat4LookAt(eye, target, up) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    const zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
    let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
    const xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
    const yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
    return new Float32Array([
      xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
      -(xx*eye[0] + xy*eye[1] + xz*eye[2]),
      -(yx*eye[0] + yy*eye[1] + yz*eye[2]),
      -(zx*eye[0] + zy*eye[1] + zz*eye[2]), 1,
    ]);
  }

  // Intersect the same triangles that were drawn, in mesh-local coordinates.
  function firstTriangleDistance(positions, model, eye, direction, limit) {
    const x = eye[0] - model[12], y = eye[1] - model[13], z = eye[2] - model[14];
    const local = (v, j) => v[0]*model[j] + v[1]*model[j+1] + v[2]*model[j+2];
    const origin = [x, y, z];
    const ox = local(origin, 0), oy = local(origin, 4), oz = local(origin, 8);
    const dx = local(direction, 0), dy = local(direction, 4), dz = local(direction, 8);
    let nearest = limit;
    for (let i = 0; i < positions.length; i += 9) {
      const ax = positions[i], ay = positions[i+1], az = positions[i+2];
      const bx = positions[i+3]-ax, by = positions[i+4]-ay, bz = positions[i+5]-az;
      const cx = positions[i+6]-ax, cy = positions[i+7]-ay, cz = positions[i+8]-az;
      const px = dy*cz-dz*cy, py = dz*cx-dx*cz, pz = dx*cy-dy*cx;
      const det = bx*px + by*py + bz*pz;
      if (Math.abs(det) < 1e-12) continue;
      const tx = ox-ax, ty = oy-ay, tz = oz-az;
      const u = (tx*px + ty*py + tz*pz) / det;
      if (u < 0 || u > 1) continue;
      const qx = ty*bz-tz*by, qy = tz*bx-tx*bz, qz = tx*by-ty*bx;
      const v = (dx*qx + dy*qy + dz*qz) / det;
      if (v < 0 || u+v > 1) continue;
      const distance = (cx*qx + cy*qy + cz*qz) / det;
      if (distance > 0 && distance < nearest) nearest = distance;
    }
    return nearest;
  }

  // ---- Binary / ASCII STL Parser (for attached robot visual meshes) ----
  function parseStl(buf) {
    if (!buf || buf.byteLength < 84) return null;
    const dv = new DataView(buf);
    const count = dv.getUint32(80, true);
    if (84 + count * 50 !== buf.byteLength) {
      const txt = new TextDecoder().decode(buf);
      const verts = [], norms = [];
      const re = /facet\s+normal\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)[\s\S]*?vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)[\s\S]*?vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)[\s\S]*?vertex\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)/g;
      let m;
      while ((m = re.exec(txt)) !== null) {
        const nx = +m[1], ny = +m[2], nz = +m[3];
        for (let k = 0; k < 3; k++) { verts.push(+m[4 + k*3], +m[5 + k*3], +m[6 + k*3]); norms.push(nx, ny, nz); }
      }
      return { pos: new Float32Array(verts), nrm: new Float32Array(norms), vertexCount: verts.length / 3 };
    }
    const pos = new Float32Array(count * 9), nrm = new Float32Array(count * 9);
    let off = 84;
    for (let i = 0; i < count; i++) {
      let nx = dv.getFloat32(off, true), ny = dv.getFloat32(off + 4, true), nz = dv.getFloat32(off + 8, true);
      const ax = dv.getFloat32(off + 12, true), ay = dv.getFloat32(off + 16, true), az = dv.getFloat32(off + 20, true);
      const bx = dv.getFloat32(off + 24, true), by = dv.getFloat32(off + 28, true), bz = dv.getFloat32(off + 32, true);
      const cx = dv.getFloat32(off + 36, true), cy = dv.getFloat32(off + 40, true), cz = dv.getFloat32(off + 44, true);
      off += 50;
      if (Math.hypot(nx, ny, nz) < 1e-6) {
        const ux = bx - ax, uy = by - ay, uz = bz - az, vx = cx - ax, vy = cy - ay, vz = cz - az;
        nx = uy * vz - uz * vy; ny = uz * vx - ux * vz; nz = ux * vy - uy * vx;
        const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
      }
      const p = i * 9;
      pos[p] = ax; pos[p+1] = ay; pos[p+2] = az;
      pos[p+3] = bx; pos[p+4] = by; pos[p+5] = bz;
      pos[p+6] = cx; pos[p+7] = cy; pos[p+8] = cz;
      for (let k = 0; k < 3; k++) { nrm[p + k*3] = nx; nrm[p + k*3 + 1] = ny; nrm[p + k*3 + 2] = nz; }
    }
    return { pos, nrm, vertexCount: count * 3 };
  }

  // Geometry belongs to the robot host. Persist only its decoded static STL,
  // scoped to the service and model. Live transforms still come from kinematics.
  let geometryDatabase;
  function geometryStore(mode, operation) {
    if (!geometryDatabase) {
      geometryDatabase = new Promise((resolve, reject) => {
        const open = indexedDB.open('trax-twin-geometry', 1);
        open.onupgradeneeded = () => open.result.createObjectStore('stl');
        open.onerror = () => reject(open.error);
        open.onblocked = () => reject(new Error('Geometry store busy'));
        open.onsuccess = () => resolve(open.result);
      });
    }
    return geometryDatabase.then(db => new Promise((resolve, reject) => {
      const tx = db.transaction('stl', mode);
      const request = operation(tx.objectStore('stl'));
      tx.oncomplete = () => resolve(request.result);
      tx.onabort = () => reject(tx.error);
      tx.onerror = () => reject(tx.error);
    }));
  }

  // Legacy hosts publish paths without content IDs. Identify the bundled
  // SO-101 CAD by its release manifest before importing decoded vertices.
  let so101Manifest;
  async function bundledDigest(model, path) {
    if (model !== 'lerobot_so101_6dof') return '';
    so101Manifest ??= fetch(new URL('../static/so101-meshes.json', document.baseURI))
      .then(response => response.ok ? response.json() : {}).catch(() => ({}));
    return (await so101Manifest)[path] || '';
  }

  async function loadGeometry(url, modelKey, releaseDigest, hostDigest) {
    const key = modelKey + ':' + releaseDigest;
    let saved = await geometryStore('readonly', store => store.get(key)).catch(() => null);
    if (!(saved?.pos instanceof Float32Array && saved.nrm instanceof Float32Array &&
          saved.vertexCount > 0 && saved.pos.length === saved.vertexCount * 3 && saved.nrm.length === saved.pos.length)) saved = null;
    if (saved && ((hostDigest && saved.verified && saved.bundled) || saved.expires > Date.now())) return saved;

    const headers = saved?.etag ? {'If-None-Match': saved.etag} : {};
    const response = await fetch(url, {headers, cache: 'no-store'});
    const unchanged = response.status === 304 && saved;
    if (!unchanged && !response.ok) return null;
    const buffer = unchanged ? null : await response.arrayBuffer();
    const mesh = unchanged ? saved : parseStl(buffer);
    if (!mesh?.vertexCount) return null;
    const policy = response.headers.get('Cache-Control') || (unchanged ? saved.policy : '') || '';
    const noStore = /\bno-store\b/i.test(policy);
    let bundled = unchanged && saved.bundled;
    let verified = unchanged && saved.verified;
    if (buffer && (hostDigest || (noStore && releaseDigest)) && globalThis.crypto?.subtle) {
      const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', buffer));
      const digest = Array.from(hash, byte => byte.toString(16).padStart(2, '0')).join('');
      if (hostDigest && hostDigest !== digest) return null;
      verified = Boolean(hostDigest && digest === hostDigest);
      bundled = digest === releaseDigest;
    }
    // A proxy may disable HTTP response caching for the entire application.
    // Only use the user's local CAD library for independently identified public
    // release geometry in that case; never store the HTTP response.
    if (noStore && !bundled) {
      if (saved) await geometryStore('readwrite', store => store.delete(key)).catch(() => {});
    } else {
      const ttl = /(?:^|,)\s*max-age=(\d+)/i.exec(policy);
      const age = Number(response.headers.get('Age')) || 0;
      const freshSeconds = /\bno-cache\b/i.test(policy) ? 0 : Math.max(0, Number(ttl?.[1] || 0) - age);
      const etag = response.headers.get('ETag') || (unchanged ? saved.etag : '');
      const lifetime = noStore && bundled ? 3600 : freshSeconds;
      const record = {...mesh, etag, policy, bundled, verified, expires: Date.now() + lifetime * 1000};
      await geometryStore('readwrite', store => store.put(record, key)).catch(() => {});
    }
    return mesh;
  }

  // ---- Procedural Primitives for Measured Entities & Annotations ----
  function pushRing(pos, col, cx, cy, z, r, segs, rgb) {
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
      pos.push(cx + r * Math.cos(a0), cy + r * Math.sin(a0), z, cx + r * Math.cos(a1), cy + r * Math.sin(a1), z);
      col.push(rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2]);
    }
  }
  function pushTriad(pos, col, mat, size) {
    const ox = mat[12], oy = mat[13], oz = mat[14];
    const axes = [
      [[mat[0]*size, mat[1]*size, mat[2]*size], [0.95, 0.28, 0.28]],
      [[mat[4]*size, mat[5]*size, mat[6]*size], [0.22, 0.84, 0.42]],
      [[mat[8]*size, mat[9]*size, mat[10]*size], [0.30, 0.62, 0.98]],
    ];
    for (const [v, rgb] of axes) {
      pos.push(ox, oy, oz, ox + v[0], oy + v[1], oz + v[2]);
      col.push(rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2]);
    }
  }
  function buildCylinder(radius, zMin, zMax, segs) {
    const pos = [], nrm = [];
    const r = Math.max(0.008, Number(radius) || 0.024);
    const z0 = Number(zMin ?? -0.036), z1 = Math.max(z0 + 0.008, Number(zMax ?? 0.036));
    const tri = (a, b, c, n) => {
      pos.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
      nrm.push(n[0], n[1], n[2], n[0], n[1], n[2], n[0], n[1], n[2]);
    };
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
      const c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1);
      const am = 0.5 * (a0 + a1), nm = [Math.cos(am), Math.sin(am), 0];
      const b0 = [r*c0, r*s0, z0], b1 = [r*c1, r*s1, z0], t0 = [r*c0, r*s0, z1], t1 = [r*c1, r*s1, z1];
      tri(b0, b1, t1, nm); tri(b0, t1, t0, nm);
      tri([0, 0, z1], t0, t1, [0, 0, 1]);
      tri([0, 0, z0], b1, b0, [0, 0, -1]);
    }
    return { pos: new Float32Array(pos), nrm: new Float32Array(nrm), vertexCount: pos.length / 3 };
  }
  function buildBox(minM, maxM) {
    const [x0, y0, z0] = minM, [x1, y1, z1] = maxM;
    const pos = [], nrm = [];
    const quad = (a, b, c, d, n) => {
      for (const p of [a, b, c, a, c, d]) { pos.push(p[0], p[1], p[2]); nrm.push(n[0], n[1], n[2]); }
    };
    quad([x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],[0,0,1]);
    quad([x0,y1,z0],[x1,y1,z0],[x1,y0,z0],[x0,y0,z0],[0,0,-1]);
    quad([x1,y0,z0],[x1,y1,z0],[x1,y1,z1],[x1,y0,z1],[1,0,0]);
    quad([x0,y1,z0],[x0,y0,z0],[x0,y0,z1],[x0,y1,z1],[-1,0,0]);
    quad([x0,y1,z0],[x0,y1,z1],[x1,y1,z1],[x1,y1,z0],[0,1,0]);
    quad([x0,y0,z1],[x0,y0,z0],[x1,y0,z0],[x1,y0,z1],[0,-1,0]);
    return { pos: new Float32Array(pos), nrm: new Float32Array(nrm), vertexCount: pos.length / 3 };
  }

  // ---- Main Viewer Class ----
  class EvidenceSceneViewer {
    constructor(canvas, statusEl, metaEl, stageEl) {
      this.canvas = canvas;
      this.statusEl = statusEl;
      this.metaEl = metaEl;
      this.stageEl = stageEl;
      this._t0 = performance.now();
      this.gl = canvas.getContext('webgl', { antialias: true, preserveDrawingBuffer: true });
      this.layers = { mesh: true, robot: true, cameras: true, traj: true, limits: false, tf: false, pts: false };
      this.pickMode = false;

      // View framing centered cleanly over the tabletop workspace
      this.azimuth = -0.68;
      this.elevation = 0.50;
      this.distance = 0.78;
      this.target = [0.22, 0.0, 0.08];
      this.preferenceKey = 'trax:twin:view:' + SERVICE_BASE;
      try {
        const saved = JSON.parse(localStorage.getItem(this.preferenceKey)) || {};
        for (const key of Object.keys(this.layers)) {
          if (typeof saved.layers?.[key] === 'boolean') this.layers[key] = saved.layers[key];
        }
        if (Number.isFinite(saved.azimuth) && saved.elevation >= -1.25 && saved.elevation <= 1.45 &&
            Number.isFinite(saved.elevation) && Number.isFinite(saved.distance) && saved.distance >= 0.28 &&
            saved.distance <= 2.2 && saved.target?.length === 3 && saved.target.every(Number.isFinite)) {
          this.azimuth = saved.azimuth;
          this.elevation = saved.elevation;
          this.distance = saved.distance;
          this.target = saved.target;
        }
      } catch (_) { /* Preferences are optional on storage-restricted browsers. */ }
      this.worldOrigin = [0.13, 0.0, 1.0]; // updated dynamically from robot base or tabletop surface

      this.snapshot = null;
      this.kinematics = null;
      this.surfaceKey = null;
      this.surfaceBuf = null;     // decoded ESTM measured tabletop mesh
      this.surfaceTris = 0;
      this.entityMeshes = [];     // committed solid entities
      this.entityRingBuf = null;  // observability halos around entities
      this.stlCache = new Map();  // asset_path -> {posBuf, nrmBuf, count}
      this.stlLoading = new Set();
      this.camBuf = null;
      this.zonesBuf = null;
      this.limitsBuf = null;
      this.ptsBuf = null;
      this.ptsCount = 0;
      this.trail = [];
      this.trailBuf = null;
      this.trailCount = 0;
      this.selTarget = null;
      this.selBuf = null;
      this.deckBuf = null;
      this.gridBuf = null;
      this.lastViewProj = null;

      if (!this.gl) {
        this._setStatus('WebGL unavailable in this browser.');
        return;
      }
      this._initShaders();
      this._buildStudioDeck();
      this._bindControls();
      this._bindButtons();
      this._bindParentBridge();
      this._startRenderLoop();
      this._startPolling();
    }

    _setStatus(msg) { if (this.statusEl) this.statusEl.textContent = msg; }

    _compile(type, src) {
      const gl = this.gl;
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    }
    _link(vs, fs) {
      const gl = this.gl;
      const p = gl.createProgram();
      gl.attachShader(p, this._compile(gl.VERTEX_SHADER, vs));
      gl.attachShader(p, this._compile(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(p);
      return p;
    }

    _initShaders() {
      // 1. Studio 3-point shaded mesh program (robot links & measured solid entities)
      this.meshProg = this._link(
        `attribute vec3 aPos; attribute vec3 aNrm;
         uniform mat4 uMVP; uniform mat4 uModel;
         varying vec3 vNrm;
         void main(){
           vNrm = mat3(uModel) * aNrm;
           gl_Position = uMVP * vec4(aPos, 1.0);
         }`,
        `precision mediump float;
         uniform vec4 uColor;
         varying vec3 vNrm;
         void main(){
           vec3 n = normalize(vNrm);
           float key = max(dot(n, normalize(vec3(0.55, -0.45, 0.85))), 0.0);
           float fill = max(dot(n, normalize(vec3(-0.65, 0.55, 0.50))), 0.0);
           float rim = pow(1.0 - abs(dot(n, normalize(vec3(0.0, 0.0, 1.0)))), 2.0) * 0.14;
           float lit = 0.34 + 0.56 * key + 0.24 * fill + rim;
           gl_FragColor = vec4(min(uColor.rgb * lit, vec3(1.0)), uColor.a);
         }`
      );
      // 2. Per-vertex colored shaded mesh program (ESTM binary surface mesh)
      this.vcolMeshProg = this._link(
        `attribute vec3 aPos; attribute vec3 aNrm; attribute vec3 aCol;
         uniform mat4 uMVP;
         varying vec3 vNrm; varying vec3 vCol;
         void main(){
           vNrm = aNrm; vCol = aCol;
           gl_Position = uMVP * vec4(aPos, 1.0);
         }`,
        `precision mediump float;
         varying vec3 vNrm; varying vec3 vCol;
         void main(){
           vec3 n = normalize(vNrm);
           float key = max(dot(n, normalize(vec3(0.45, -0.35, 0.88))), 0.0);
           float fill = max(dot(n, normalize(vec3(-0.55, 0.50, 0.55))), 0.0);
           float lit = 0.50 + 0.42 * key + 0.18 * fill;
           gl_FragColor = vec4(min(vCol * lit, vec3(1.0)), 1.0);
         }`
      );
      // 3. Lines & points program (frustums, rings, TF, trail, optional raw surfels)
      this.lineProg = this._link(
        `attribute vec3 aPos; attribute vec3 aCol;
         uniform mat4 uMVP; uniform float uPointSize;
         varying vec3 vCol;
         void main(){ vCol = aCol; gl_PointSize = uPointSize; gl_Position = uMVP * vec4(aPos, 1.0); }`,
        `precision mediump float; varying vec3 vCol;
         void main(){ gl_FragColor = vec4(vCol, 1.0); }`
      );
    }

    _makeLineBuf(posArr, colArr) {
      const gl = this.gl;
      const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(posArr), gl.STATIC_DRAW);
      const cb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(colArr), gl.STATIC_DRAW);
      return { pb, cb, count: posArr.length / 3 };
    }
    _disposeLineBuf(b) {
      if (!b || !this.gl) return;
      this.gl.deleteBuffer(b.pb); this.gl.deleteBuffer(b.cb);
    }

    _buildStudioDeck() {
      const gl = this.gl;
      const deck = buildBox([-0.14, -0.36, -0.008], [0.58, 0.36, -0.002]);
      const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, deck.pos, gl.STATIC_DRAW);
      const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, deck.nrm, gl.STATIC_DRAW);
      this.deckBuf = { pb, nb, positions: deck.pos, count: deck.vertexCount };

      const pos = [], col = [];
      for (let x = -0.10; x <= 0.56; x += 0.10) {
        pos.push(x, -0.35, -0.001, x, 0.35, -0.001);
        col.push(0.20, 0.27, 0.38, 0.20, 0.27, 0.38);
      }
      for (let y = -0.30; y <= 0.31; y += 0.10) {
        pos.push(-0.14, y, -0.001, 0.58, y, -0.001);
        col.push(0.20, 0.27, 0.38, 0.20, 0.27, 0.38);
      }
      this.gridBuf = this._makeLineBuf(pos, col);
    }

    _saveView() {
      try {
        const {layers, azimuth, elevation, distance, target} = this;
        localStorage.setItem(this.preferenceKey, JSON.stringify({layers, azimuth, elevation, distance, target}));
      } catch (_) { /* Continue with in-memory settings. */ }
    }

    _bindButtons() {
      for (const key of ['mesh', 'robot', 'cameras', 'traj', 'limits', 'tf', 'pts']) {
        const el = document.getElementById('btn-' + key);
        if (!el) continue;
        el.classList.toggle('on', this.layers[key]);
        el.setAttribute('aria-pressed', this.layers[key]);
        el.addEventListener('click', () => {
          this.layers[key] = !this.layers[key];
          this._saveView();
          el.classList.toggle('on', this.layers[key]);
          el.setAttribute('aria-pressed', this.layers[key]);
          if (key === 'pts' && this.layers.pts) this._fetchSurfels();
        });
      }
      const pickBtn = document.getElementById('btn-pick');
      if (pickBtn) {
        pickBtn.setAttribute('aria-pressed', this.pickMode);
        pickBtn.addEventListener('click', () => {
          this.pickMode = !this.pickMode;
          pickBtn.classList.toggle('on', this.pickMode);
          pickBtn.setAttribute('aria-pressed', this.pickMode);
          document.getElementById('display-settings').hidePopover();
          if (this.stageEl) this.stageEl.classList.toggle('picking', this.pickMode);
          this._setStatus(this.pickMode
            ? 'PICK MODE: click measured tabletop or entity to commit a shared SceneStore target'
            : this._defaultStatus());
        });
      }
      const rescanBtn = document.getElementById('btn-rescan');
      if (rescanBtn) {
        rescanBtn.addEventListener('click', () => this.refreshAll(true));
      }
    }

    _bindParentBridge() {
      window.addEventListener('message', (ev) => {
        const d = ev.data;
        if (!d || typeof d !== 'object') return;
        if (d.type === 'evidencescene:sync') this.refreshAll(!!d.force);
        if (d.type === 'evidencescene:clearTrail') {
          this.trail = []; this.trailCount = 0;
          this._disposeLineBuf(this.trailBuf); this.trailBuf = null;
        }
      });
    }

    _bindControls() {
      let dragging = false, moved = false, lx = 0, ly = 0;
      this.canvas.addEventListener('mousedown', (e) => { dragging = true; moved = false; lx = e.clientX; ly = e.clientY; });
      window.addEventListener('mouseup', () => { if (dragging && moved) this._saveView(); dragging = false; });
      window.addEventListener('mousemove', (e) => {
        if (!dragging) return;
        const dx = e.clientX - lx, dy = e.clientY - ly;
        if (Math.hypot(dx, dy) > 2) moved = true;
        lx = e.clientX; ly = e.clientY;
        if (e.shiftKey || e.buttons === 2) {
          this.target[0] -= dx * 0.001; this.target[2] += dy * 0.001;
        } else {
          this.azimuth -= dx * 0.008;
          this.elevation = Math.max(-1.25, Math.min(1.45, this.elevation + dy * 0.008));
        }
      });
      this.canvas.addEventListener('click', (e) => {
        if (moved || !this.pickMode) return;
        const hit = this._pickRenderedSurface(e.clientX, e.clientY);
        if (hit) this._commitSurfacePick(hit);
        else this._setStatus("Pick a visible measured object or tabletop surface.");
      });
      this.canvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        this.distance = Math.max(0.28, Math.min(2.2, this.distance * (1 + e.deltaY * 0.001)));
        this._saveView();
      }, { passive: false });
      this.canvas.addEventListener('dblclick', () => {
        this.azimuth = -0.68; this.elevation = 0.50; this.distance = 0.78; this.target = [0.22, 0.0, 0.08];
        this._saveView();
      });
    }

    _pickRenderedSurface(clientX, clientY) {
      const view = this.drawnView;
      if (!view?.cursor) return null;
      const rect = this.canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return null;
      const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
      const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
      const {eye, target, aspect} = view;
      let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
      const fl = Math.hypot(fx, fy, fz) || 1; fx /= fl; fy /= fl; fz /= fl;
      let rx = fy, ry = -fx, rz = 0;
      const rl = Math.hypot(rx, ry) || 1; rx /= rl; ry /= rl;
      const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
      const tanHalf = Math.tan(Math.PI / 8);
      let dx = fx + rx * (ndcX * tanHalf * aspect) + ux * (ndcY * tanHalf);
      let dy = fy + ry * (ndcX * tanHalf * aspect) + uy * (ndcY * tanHalf);
      let dz = fz + rz * (ndcX * tanHalf * aspect) + uz * (ndcY * tanHalf);
      const dl = Math.hypot(dx, dy, dz) || 1; dx /= dl; dy /= dl; dz /= dl;
      const direction = [dx, dy, dz];
      let distance = Infinity, entity = null;
      for (const mesh of view.meshes) {
        const hit = firstTriangleDistance(mesh.positions, mesh.model, eye, direction, distance);
        if (hit < distance) {
          distance = hit;
          entity = mesh.entity;
        }
      }
      if (!entity) return null;
      return {entity_id: entity, expected_cursor: view.cursor,
              target_xyz_m: eye.map((v, i) => view.origin[i] + v + distance * direction[i])};
    }

    async _commitSurfacePick(hit) {
      try {
        const resp = await fetch(apiUrl('v1/select_surface'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            ...hit,
            reviewer_id: 'operator',
            reason: 'evidencescene_viewer_selection',
          }),
        });
        const data = await resp.json();
        if (resp.status === 409) {
          await this.refreshAll(false);
          this._setStatus('The scene changed. Confirm your selection on the updated view.');
          return;
        }
        if (!resp.ok || !data.ok) throw new Error(data.status || data.error || resp.statusText);
        this.pickMode = false;
        const btn = document.getElementById('btn-pick');
        if (btn) {
          btn.classList.remove('on');
          btn.setAttribute('aria-pressed', 'false');
        }
        if (this.stageEl) this.stageEl.classList.remove('picking');
        this._setSelectedTarget(data.selected_surface_target);
        await this.refreshAll(false);
        if (window.parent && window.parent !== window) {
          window.parent.postMessage({ type: 'evidencescene:selected', payload: data }, '*');
        }
      } catch (err) {
        this._setStatus('Surface selection failed: ' + err.message);
      }
    }

    _meshKey(mesh) {
      return JSON.stringify([SERVICE_BASE, this.kinematics?.robot_model, this.kinematics?.evidence_source,
                             mesh.asset_path, mesh.asset_sha256 || '']);
    }

    async _ensureStl(mesh) {
      const assetPath = mesh.asset_path;
      const key = this._meshKey(mesh);
      if (this.stlCache.has(key) || this.stlLoading.has(key)) return;
      this.stlLoading.add(key);
      try {
        const digest = await bundledDigest(this.kinematics?.robot_model, assetPath);
        const parsed = await loadGeometry(apiUrl('v1/robot/assets/' + assetPath.replace(/^\/+/, '')), key, digest, mesh.asset_sha256);
        if (!parsed || !parsed.vertexCount) return;
        const gl = this.gl;
        const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, parsed.pos, gl.STATIC_DRAW);
        const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, parsed.nrm, gl.STATIC_DRAW);
        this.stlCache.set(key, { pb, nb, positions: parsed.pos, count: parsed.vertexCount });
      } catch (_) {
      } finally {
        this.stlLoading.delete(key);
      }
    }

    _surfaceKey(snap) {
      const ref = snap?.surfaces?.tabletop?.geometry_ref;
      return ref && JSON.stringify([snap.cursor.scene_id, snap.cursor.epoch, ref.owner_epoch, ref.owner_version]);
    }

    async _fetchSurfaceEstm(ownerId, geoKey) {
      if (this.surfaceKey === geoKey && this.surfaceBuf) return;
      try {
        const resp = await fetch(apiUrl(`v1/surfaces/${encodeURIComponent(ownerId)}.estm`));
        if (!resp.ok) return;
        const decoded = window.EvidenceSceneESTM.decode(await resp.arrayBuffer());
        const h = decoded.header;
        if (!decoded.vertexCount || this._surfaceKey(this.snapshot) !== geoKey ||
            JSON.stringify([h.cursor?.scene_id, h.cursor?.epoch, h.owner_epoch, h.owner_version]) !== geoKey) return;
        const gl = this.gl;
        if (this.surfaceBuf) {
          gl.deleteBuffer(this.surfaceBuf.pb);
          gl.deleteBuffer(this.surfaceBuf.nb);
          gl.deleteBuffer(this.surfaceBuf.cb);
        }
        // Shift from scene frame into viewer-local frame (relative to worldOrigin)
        const ox = this.worldOrigin[0], oy = this.worldOrigin[1], oz = this.worldOrigin[2];
        const shifted = new Float32Array(decoded.positions.length);
        for (let i = 0; i < decoded.positions.length; i += 3) {
          shifted[i]     = decoded.positions[i]     - ox;
          shifted[i + 1] = decoded.positions[i + 1] - oy;
          shifted[i + 2] = decoded.positions[i + 2] - oz;
        }
        const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, shifted, gl.STATIC_DRAW);
        const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, decoded.normals, gl.STATIC_DRAW);
        const cb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cb); gl.bufferData(gl.ARRAY_BUFFER, decoded.colors, gl.STATIC_DRAW);
        this.surfaceBuf = { pb, nb, cb, positions: shifted, count: decoded.vertexCount };
        this.surfaceTris = decoded.triangleCount;
        this.surfaceKey = geoKey;
      } catch (_) {}
    }

    async _fetchSurfels() {
      try {
        const resp = await fetch(apiUrl('v1/surfels'));
        if (!resp.ok) return;
        const data = await resp.json();
        const pts = data.surfels || [];
        const ox = this.worldOrigin[0], oy = this.worldOrigin[1], oz = this.worldOrigin[2];
        const pos = [], col = [];
        for (const s of pts) {
          pos.push(s[0] - ox, s[1] - oy, s[2] - oz);
          col.push(s[3], s[4], s[5]);
        }
        this._disposeLineBuf(this.ptsBuf);
        this.ptsBuf = pos.length ? this._makeLineBuf(pos, col) : null;
        this.ptsCount = pts.length;
      } catch (_) {}
    }

    _rebuildEntities(snap) {
      const gl = this.gl;
      for (const em of this.entityMeshes) { gl.deleteBuffer(em.pb); gl.deleteBuffer(em.nb); }
      this.entityMeshes = [];
      this._disposeLineBuf(this.entityRingBuf);
      this.entityRingBuf = null;

      const ringPos = [], ringCol = [];
      const ents = (snap && snap.entities) ? snap.entities : {};
      for (const [eid, ent] of Object.entries(ents)) {
        if (eid === 'fixed_tabletop' || !ent.measured_primitive || !ent.scene_from_entity) continue;
        const mp = ent.measured_primitive;
        let geom = null;
        if (mp.shape === 'cylinder') geom = buildCylinder(mp.radius_m, mp.z_min_m, mp.z_max_m, 28);
        else if (mp.shape === 'box' && mp.min_m && mp.max_m) geom = buildBox(mp.min_m, mp.max_m);
        if (!geom || !geom.vertexCount) continue;

        const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, geom.pos, gl.STATIC_DRAW);
        const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, geom.nrm, gl.STATIC_DRAW);
        const c = mp.mean_rgb || [0.85, 0.25, 0.25];
        const model = mat4FromRowMajor(ent.scene_from_entity, this.worldOrigin);
        this.entityMeshes.push({
          id: eid, pb, nb, positions: geom.pos, count: geom.vertexCount, model,
          rgba: [Math.min(1, c[0] * 1.12), Math.min(1, c[1] * 1.12), Math.min(1, c[2] * 1.12), 1.0],
          rank: ent.observability ? ent.observability.rank : null,
        });
        // Subtle observability halo on table plane under the entity (amber = partial rank e.g. 5/6 cylinder yaw; green = full 6/6)
        const lx = ent.world_m[0] - this.worldOrigin[0];
        const ly = ent.world_m[1] - this.worldOrigin[1];
        const rad = mp.shape === 'cylinder' ? (Number(mp.radius_m || 0.024) + 0.012) : 0.052;
        const rank = ent.observability ? Number(ent.observability.rank || 0) : 0;
        const haloRgb = rank >= 6 ? [0.18, 0.85, 0.52] : [0.98, 0.74, 0.20];
        pushRing(ringPos, ringCol, lx, ly, 0.002, rad, 32, haloRgb);
      }
      if (ringPos.length) this.entityRingBuf = this._makeLineBuf(ringPos, ringCol);
    }

    _rebuildCameras(snap) {
      this._disposeLineBuf(this.camBuf);
      this.camBuf = null;
      const cams = (snap && snap.cameras) ? snap.cameras : [];
      if (!cams.length) return;
      const ox = this.worldOrigin[0], oy = this.worldOrigin[1], oz = this.worldOrigin[2];
      const pos = [], col = [];
      for (const cam of cams) {
        const T = cam.T_world_cam;
        if (!T || T.length !== 4) continue;
        const isWrist = cam.mount === 'eye_in_hand' || cam.name === 'wrist';
        const rgb = isWrist ? [0.98, 0.68, 0.16] : [0.22, 0.78, 0.98];
        const d = isWrist ? 0.052 : 0.092;
        const fovy = ((Number(cam.fovy_deg) || 64) * Math.PI) / 180;
        const aspect = Number(cam.aspect) || 1.7778;
        const hy = d * Math.tan(fovy * 0.5), hx = hy * aspect;
        const xform = (p) => [
          T[0][0]*p[0] + T[0][1]*p[1] + T[0][2]*p[2] + T[0][3] - ox,
          T[1][0]*p[0] + T[1][1]*p[1] + T[1][2]*p[2] + T[1][3] - oy,
          T[2][0]*p[0] + T[2][1]*p[1] + T[2][2]*p[2] + T[2][3] - oz,
        ];
        const o = xform([0, 0, 0]);
        const corners = [xform([-hx,-hy,d]), xform([hx,-hy,d]), xform([hx,hy,d]), xform([-hx,hy,d])];
        for (const c of corners) { pos.push(o[0],o[1],o[2], c[0],c[1],c[2]); col.push(...rgb, ...rgb); }
        for (let i = 0; i < 4; i++) {
          const a = corners[i], b = corners[(i + 1) % 4];
          pos.push(a[0],a[1],a[2], b[0],b[1],b[2]); col.push(...rgb, ...rgb);
        }
      }
      if (pos.length) this.camBuf = this._makeLineBuf(pos, col);
    }

    _rebuildZonesAndLimits(kin) {
      this._disposeLineBuf(this.zonesBuf); this.zonesBuf = null;
      this._disposeLineBuf(this.limitsBuf); this.limitsBuf = null;
      if (!kin) return;
      const ox = this.worldOrigin[0], oy = this.worldOrigin[1], oz = this.worldOrigin[2];
      const zp = [], zc = [];
      const zColors = { target_zone_a: [0.12, 0.78, 0.98], target_zone_b: [0.98, 0.72, 0.16], station_pad: [0.16, 0.88, 0.50] };
      for (const [name, xyz] of Object.entries(kin.zones || {})) {
        const rgb = zColors[name] || [0.55, 0.65, 0.80];
        pushRing(zp, zc, xyz[0] - ox, xyz[1] - oy, xyz[2] - oz + 0.0025, 0.044, 36, rgb);
        pushRing(zp, zc, xyz[0] - ox, xyz[1] - oy, xyz[2] - oz + 0.0025, 0.024, 24, rgb);
      }
      if (zp.length) this.zonesBuf = this._makeLineBuf(zp, zc);

      const wb = kin.workspace_bounds_m;
      if (wb) {
        const lp = [], lc = [];
        const rMin = Number(wb.radial_from_base_min_m || 0.10);
        const rMax = Number(wb.radial_from_base_max_m || 0.34);
        const zLo = Number(wb.z_min_m || oz + 0.025) - oz;
        const zHi = Number(wb.z_max_m || oz + 0.28) - oz;
        pushRing(lp, lc, 0, 0, zLo, rMax, 48, [0.12, 0.68, 0.88]);
        pushRing(lp, lc, 0, 0, zHi, rMax, 48, [0.12, 0.68, 0.88]);
        pushRing(lp, lc, 0, 0, zLo, rMin, 32, [0.95, 0.45, 0.35]);
        for (let i = 0; i < 8; i++) {
          const a = (i / 8) * Math.PI * 2;
          lp.push(rMax*Math.cos(a), rMax*Math.sin(a), zLo, rMax*Math.cos(a), rMax*Math.sin(a), zHi);
          lc.push(0.14, 0.55, 0.76, 0.14, 0.55, 0.76);
        }
        this.limitsBuf = this._makeLineBuf(lp, lc);
      }
    }

    _setSelectedTarget(sel) {
      this.selTarget = sel || null;
      this._disposeLineBuf(this.selBuf); this.selBuf = null;
      if (!sel || !sel.scene_point_m) return;
      const lx = sel.scene_point_m[0] - this.worldOrigin[0];
      const ly = sel.scene_point_m[1] - this.worldOrigin[1];
      const lz = sel.scene_point_m[2] - this.worldOrigin[2];
      const pos = [], col = [];
      const gold = [1.0, 0.82, 0.14];
      pushRing(pos, col, lx, ly, lz + 0.004, 0.018, 28, gold);
      pushRing(pos, col, lx, ly, lz + 0.004, 0.030, 28, [1.0, 0.58, 0.12]);
      pos.push(lx - 0.024, ly, lz + 0.005, lx + 0.024, ly, lz + 0.005, lx, ly - 0.024, lz + 0.005, lx, ly + 0.024, lz + 0.005, lx, ly, lz, lx, ly, lz + 0.055);
      for (let i = 0; i < 6; i++) col.push(...gold);
      this.selBuf = this._makeLineBuf(pos, col);
    }

    _appendTrailPoint(eeWorld) {
      if (!eeWorld || eeWorld.length < 3) return;
      const lx = eeWorld[0] - this.worldOrigin[0];
      const ly = eeWorld[1] - this.worldOrigin[1];
      const lz = eeWorld[2] - this.worldOrigin[2];
      const last = this.trail[this.trail.length - 1];
      if (last && Math.hypot(lx - last[0], ly - last[1], lz - last[2]) < 0.0025) return;
      this.trail.push([lx, ly, lz]);
      if (this.trail.length > 260) this.trail.shift();
      const pos = [], col = [];
      const n = this.trail.length;
      for (let i = 0; i < n; i++) {
        const f = i / Math.max(1, n - 1);
        pos.push(this.trail[i][0], this.trail[i][1], this.trail[i][2]);
        col.push(0.18 + 0.78 * f, 0.82 - 0.18 * f, 0.96 - 0.60 * f);
      }
      this._disposeLineBuf(this.trailBuf);
      this.trailBuf = this._makeLineBuf(pos, col);
      this.trailCount = n;
    }

    _defaultStatus() {
      const meshes = (this.kinematics && this.kinematics.meshes) ? this.kinematics.meshes : [];
      const nMeshes = meshes.length;
      const rendered = meshes.filter((m) => this.stlCache.has(this._meshKey(m))).length;
      const cur = this.snapshot && this.snapshot.cursor
        ? `ep${this.snapshot.cursor.epoch}:r${this.snapshot.cursor.revision}` : '-';
      const tgt = this.selTarget ? ` · target=${this.selTarget.entity_id}` : '';
      // No loading counter: meshes load silently. A count is shown only if they are
      // still missing after a grace period, so a real failure stays visible.
      const missing = rendered < nMeshes && performance.now() - this._t0 > MESH_GRACE_MS;
      const robot = missing ? ` · Robot meshes incomplete ${rendered}/${nMeshes}` : '';
      return `Cursor ${cur} · ESTM ${this.surfaceTris} tris${robot}${tgt} · Drag orbit, Scroll zoom`;
    }

    // The canvas stays invisible (same colour as the page) until the first complete
    // frame, so the robot never pops in piece by piece.
    _syncReady() {
      if (this._ready || !this.stageEl) return;
      const meshes = (this.kinematics && this.kinematics.meshes) ? this.kinematics.meshes : [];
      const complete = this.snapshot && meshes.every((m) => this.stlCache.has(this._meshKey(m)));
      if (complete || performance.now() - this._t0 > MESH_GRACE_MS) {
        this._ready = true;
        this.stageEl.classList.add('ready');
        this._setStatus(this._defaultStatus());
      }
    }

    async refreshAll(force) {
      try {
        const [snapResp, kinResp] = await Promise.all([
          fetch(apiUrl(force ? 'v1/snapshot?refresh=1' : 'v1/snapshot')),
          fetch(apiUrl('v1/robot/kinematics')),
        ]);
        const kin = kinResp.ok ? await kinResp.json() : null;
        if (kin && kin.available) {
          if (kin.base_pos_m && kin.base_pos_m.length === 3) {
            this.worldOrigin = kin.base_pos_m.slice();
          }
          const hadKin = !!this.kinematics;
          this.kinematics = kin;
          for (const m of kin.meshes || []) {
            if (m.asset_path) this._ensureStl(m);
          }
          if (!hadKin) this._rebuildZonesAndLimits(kin);
          if (kin.ee_pos_m) this._appendTrailPoint(kin.ee_pos_m);
        }

        if (snapResp.ok) {
          const snap = await snapResp.json();
          const prevCur = this.snapshot && this.snapshot.cursor;
          const newCur = snap.cursor;
          const curChanged = !prevCur || !newCur || prevCur.scene_id !== newCur.scene_id || prevCur.epoch !== newCur.epoch || prevCur.revision !== newCur.revision;
          this.snapshot = snap;

          if (curChanged) {
            this._rebuildEntities(snap);
            this._rebuildCameras(snap);
            this._setSelectedTarget(snap.selected_surface_target);
            const surf = snap.surfaces && snap.surfaces.tabletop;
            if (surf && surf.ready && surf.geometry_ref) {
              const gKey = this._surfaceKey(snap);
              await this._fetchSurfaceEstm('tabletop', gKey);
            }
            if (this.layers.pts) await this._fetchSurfels();
            if (window.parent && window.parent !== window) {
              window.parent.postMessage({ type: 'evidencescene:cursor', cursor: newCur, snapshot: snap }, '*');
            }
          }

          if (this.metaEl) {
            const obs = snap.observability || {};
            const ok = obs.status === 'observable';
            const curTxt = newCur ? `ep${newCur.epoch}:r${newCur.revision}` : '';
            const surfMeta = snap.surfaces && snap.surfaces.tabletop;
            const triTxt = (surfMeta && surfMeta.ready) ? `${surfMeta.triangle_count} tris (ESTM)` : `${snap.total_surfels || 0} pts`;
            this.metaEl.textContent = `${triTxt} · ${obs.rank ?? '-'}/6${curTxt ? ' · ' + curTxt : ''}`;
            this.metaEl.className = 'es-meta ' + (ok ? 'ok' : 'warn');
          }
        }
        if (!this.pickMode) this._setStatus(this._defaultStatus());
      } catch (err) {
        this._setStatus('Sync error: ' + err.message);
      }
    }

    _startPolling() {
      this.refreshAll(true);
      // Fast kinematics poll (120ms) for smooth robot arm motion; snapshot poll (600ms) for EvidenceScene updates
      setInterval(async () => {
        try {
          const r = await fetch(apiUrl('v1/robot/kinematics'));
          if (!r.ok) return;
          const kin = await r.json();
          if (kin && kin.available) {
            this.kinematics = kin;
            for (const m of kin.meshes || []) { if (m.asset_path) this._ensureStl(m); }
            if (kin.ee_pos_m) this._appendTrailPoint(kin.ee_pos_m);
          }
        } catch (_) {}
      }, 160);
      setInterval(() => this.refreshAll(false), 750);
    }

    _drawLineBuf(b, vp, mode, ptSize) {
      if (!b || !b.count) return;
      const gl = this.gl;
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.lineProg, 'uMVP'), false, vp);
      gl.uniform1f(gl.getUniformLocation(this.lineProg, 'uPointSize'), ptSize || 3.0);
      const aP = gl.getAttribLocation(this.lineProg, 'aPos');
      const aC = gl.getAttribLocation(this.lineProg, 'aCol');
      gl.bindBuffer(gl.ARRAY_BUFFER, b.pb); gl.enableVertexAttribArray(aP); gl.vertexAttribPointer(aP, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, b.cb); gl.enableVertexAttribArray(aC); gl.vertexAttribPointer(aC, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(mode, 0, b.count);
    }

    _drawSolidMesh(pb, nb, count, model, vp, rgba) {
      const gl = this.gl;
      gl.useProgram(this.meshProg);
      const aP = gl.getAttribLocation(this.meshProg, 'aPos');
      const aN = gl.getAttribLocation(this.meshProg, 'aNrm');
      gl.uniformMatrix4fv(gl.getUniformLocation(this.meshProg, 'uMVP'), false, mat4Mul(vp, model));
      gl.uniformMatrix4fv(gl.getUniformLocation(this.meshProg, 'uModel'), false, model);
      gl.uniform4fv(gl.getUniformLocation(this.meshProg, 'uColor'), rgba);
      gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.enableVertexAttribArray(aP); gl.vertexAttribPointer(aP, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.enableVertexAttribArray(aN); gl.vertexAttribPointer(aN, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.TRIANGLES, 0, count);
    }

    _render() {
      const gl = this.gl;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(100, Math.floor(this.canvas.clientWidth * dpr));
      const h = Math.max(100, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
      gl.viewport(0, 0, w, h);
      gl.clearColor(0.055, 0.082, 0.138, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);

      const eye = [
        this.target[0] + this.distance * Math.cos(this.elevation) * Math.cos(this.azimuth),
        this.target[1] + this.distance * Math.cos(this.elevation) * Math.sin(this.azimuth),
        this.target[2] + this.distance * Math.sin(this.elevation),
      ];
      const vp = mat4Mul(mat4Perspective(Math.PI / 4, w / h, 0.02, 12.0), mat4LookAt(eye, this.target, [0, 0, 1]));
      this.lastViewProj = vp;
      const meshes = [];
      this.drawnView = {eye, target: this.target.slice(), aspect: w/h, origin: this.worldOrigin.slice(),
                        cursor: this.snapshot?.cursor, meshes};

      // 1. Studio bench reference slab & metric grid
      if (this.deckBuf) {
        const model = mat4Identity();
        meshes.push({entity: null, positions: this.deckBuf.positions, model});
        this._drawSolidMesh(this.deckBuf.pb, this.deckBuf.nb, this.deckBuf.count, model, vp, [0.11, 0.15, 0.22, 1.0]);
      }
      this._drawLineBuf(this.gridBuf, vp, gl.LINES, 1.0);

      // 2. EvidenceScene ESTM binary measured tabletop surface mesh
      if (this.layers.mesh && this.surfaceBuf && this.surfaceBuf.count > 0 && this.surfaceKey === this._surfaceKey(this.snapshot)) {
        meshes.push({entity: "fixed_tabletop", positions: this.surfaceBuf.positions, model: mat4Identity()});
        gl.useProgram(this.vcolMeshProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.vcolMeshProg, 'uMVP'), false, vp);
        const aP = gl.getAttribLocation(this.vcolMeshProg, 'aPos');
        const aN = gl.getAttribLocation(this.vcolMeshProg, 'aNrm');
        const aC = gl.getAttribLocation(this.vcolMeshProg, 'aCol');
        gl.bindBuffer(gl.ARRAY_BUFFER, this.surfaceBuf.pb); gl.enableVertexAttribArray(aP); gl.vertexAttribPointer(aP, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.surfaceBuf.nb); gl.enableVertexAttribArray(aN); gl.vertexAttribPointer(aN, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.surfaceBuf.cb); gl.enableVertexAttribArray(aC); gl.vertexAttribPointer(aC, 3, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.TRIANGLES, 0, this.surfaceBuf.count);
      }

      // 3. Committed EvidenceScene solid entities + observability halos
      if (this.layers.mesh) {
        for (const em of this.entityMeshes) {
          meshes.push({entity: em.id, positions: em.positions, model: em.model});
          this._drawSolidMesh(em.pb, em.nb, em.count, em.model, vp, em.rgba);
        }
        this._drawLineBuf(this.entityRingBuf, vp, gl.LINES, 1.0);
      }

      // 4. Authoritative Robot Visual Meshes (exact 4x4 host transforms — ZERO frontend FK!)
      if (this.layers.robot && this.kinematics && this.kinematics.meshes) {
        for (const m of this.kinematics.meshes) {
          const stl = this.stlCache.get(this._meshKey(m));
          if (!stl || !m.world_from_mesh) continue;
          const model = mat4FromRowMajor(m.world_from_mesh, this.worldOrigin);
          meshes.push({entity: null, positions: stl.positions, model});
          const c = m.rgba || [0.95, 0.78, 0.14, 1.0];
          const rgba = (c[0] < 0.25 && c[1] < 0.25 && c[2] < 0.25)
            ? [0.22, 0.25, 0.30, 1.0]
            : [Math.min(1, c[0] * 1.04), Math.min(1, c[1] * 1.04), Math.min(1, c[2] * 1.04), 1.0];
          this._drawSolidMesh(stl.pb, stl.nb, stl.count, model, vp, rgba);
        }
      }

      // 5. Target zone rings, optional limits, calibrated camera frustums, trail, TF, optional raw pts
      this._drawLineBuf(this.zonesBuf, vp, gl.LINES, 1.0);
      if (this.layers.limits) this._drawLineBuf(this.limitsBuf, vp, gl.LINES, 1.0);
      if (this.layers.cameras) this._drawLineBuf(this.camBuf, vp, gl.LINES, 1.0);
      if (this.layers.traj && this.trailCount > 1) this._drawLineBuf(this.trailBuf, vp, gl.LINE_STRIP, 1.0);
      if (this.layers.pts && this.ptsCount > 0) this._drawLineBuf(this.ptsBuf, vp, gl.POINTS, 3.0);
      if (this.selBuf) this._drawLineBuf(this.selBuf, vp, gl.LINES, 1.0);

      if (this.layers.tf) {
        const tp = [], tc = [];
        for (const em of this.entityMeshes) pushTriad(tp, tc, em.model, 0.055);
        if (this.kinematics && this.kinematics.ee_pos_m) {
          const ee = this.kinematics.ee_pos_m;
          const m = mat4Identity();
          m[12] = ee[0] - this.worldOrigin[0]; m[13] = ee[1] - this.worldOrigin[1]; m[14] = ee[2] - this.worldOrigin[2];
          pushTriad(tp, tc, m, 0.065);
        }
        if (tp.length) {
          const tb = this._makeLineBuf(tp, tc);
          this._drawLineBuf(tb, vp, gl.LINES, 1.0);
          this._disposeLineBuf(tb);
        }
      }
    }

    _startRenderLoop() {
      const tick = () => { this._syncReady(); this._render(); requestAnimationFrame(tick); };
      requestAnimationFrame(tick);
    }
  }

  window.addEventListener('DOMContentLoaded', () => {
    const cv = document.getElementById('es-canvas');
    const st = document.getElementById('es-status');
    const meta = document.getElementById('es-meta');
    const stage = document.getElementById('es-stage');
    window.__esViewer = new EvidenceSceneViewer(cv, st, meta, stage);
  });
})();
