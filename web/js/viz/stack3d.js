// The transformer as a 3-D object, built from a REAL forward-pass trace.
//
//   x axis  -> token position
//   y axis  -> depth: embedding, then (after attention, after MLP) for each layer
//   plate   -> one residual-stream vector (d_model numbers, drawn as a 16x8 tile grid,
//              orange = positive, blue = negative, height = magnitude RELATIVE TO ITS ROW:
//              the stream grows ~1000x from bottom to top, so each row is normalized separately
//              and its average size ‖x‖ is printed in the row label)
//   arcs    -> attention: which earlier token each token read from (brightness = weight)
//   beams   -> how much the attention / MLP sub-layer wrote into the residual stream (‖Δx‖),
//              on ONE log scale shared by every layer, so widths are comparable across the stack
//   labels  -> logit lens: the token this layer would predict if it were the last one
import { createScene, THREE } from './scene3d.js';
import { divColor } from '../ui.js';

const DX = 2.3, DY = 1.55;
// head colors deliberately avoid the beam colors (cyan = attention write, violet = MLP write)
export const HEAD_COLORS = [0xff9f43, 0x4ade80, 0xf472b6, 0xfacc15, 0xef4444, 0x2dd4bf, 0xa3e635, 0xe879f9];
export const BEAM_COLORS = { attn: 0x5cc8ff, mlp: 0x9b8cff };

export function stack3d(container, trace, { onSelect, showLens = true, showPredictions = showLens, autoRotate = false } = {}) {
  const S = createScene(container, { autoRotate });
  const { scene, camera, controls } = S;
  const T = trace.tokens.length, L = trace.layers.length, d = trace.config.d_model;
  const cols = 16, rows = Math.ceil(d / cols), cell = 0.1;
  const levels = [{ name: 'embedding', vec: trace.embed, lens: trace.lens_embed }];
  trace.layers.forEach((ly, l) => {
    levels.push({ name: `L${l + 1} + attention`, vec: ly.resid_mid, lens: ly.lens_mid, layer: l, kind: 'attn' });
    levels.push({ name: `L${l + 1} + MLP`, vec: ly.resid_post, lens: ly.lens_post, layer: l, kind: 'mlp' });
  });
  const NL = levels.length;
  const rowNorm = (lv) => lv.vec.reduce((a, v) => a + Math.sqrt(v.reduce((b, x) => b + x * x, 0)), 0) / lv.vec.length;
  levels.forEach(lv => { lv.meanNorm = rowNorm(lv); });
  const posOf = (t, lv) => new THREE.Vector3(t * DX, lv * DY, 0);

  // ---------------------------------------------------------------- plates (one InstancedMesh per level)
  const box = new THREE.BoxGeometry(cell * 0.86, 1, cell * 0.86);
  const plateMeshes = [], pickPlanes = [];
  const dummy = new THREE.Object3D();
  levels.forEach((lv, li) => {
    const flat = lv.vec.flat();
    const rms = Math.sqrt(flat.reduce((a, v) => a + v * v, 0) / flat.length) || 1;
    const scale = 2.2 * rms;
    const mat = new THREE.MeshLambertMaterial({ vertexColors: false });
    const mesh = new THREE.InstancedMesh(box, mat, T * d);
    let k = 0;
    const col = new THREE.Color();
    for (let t = 0; t < T; t++) {
      const base = posOf(t, li);
      for (let i = 0; i < d; i++) {
        const v = lv.vec[t][i];
        const r = Math.floor(i / cols), c = i % cols;
        const hgt = 0.02 + Math.min(1, Math.abs(v) / scale) * 0.34;
        dummy.position.set(base.x + (c - (cols - 1) / 2) * cell, base.y + hgt / 2, base.z + (r - (rows - 1) / 2) * cell);
        dummy.scale.set(1, hgt, 1);
        dummy.updateMatrix();
        mesh.setMatrixAt(k, dummy.matrix);
        const [R, G, B] = divColor(v, scale);
        col.setRGB(R / 255, G / 255, B / 255, THREE.SRGBColorSpace);
        mesh.setColorAt(k, col);
        k++;
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
    mesh.instanceColor.needsUpdate = true;
    scene.add(mesh);
    plateMeshes.push(mesh);
    // invisible pick planes + faint base for each plate
    for (let t = 0; t < T; t++) {
      const p = posOf(t, li);
      const plane = new THREE.Mesh(new THREE.BoxGeometry(cols * cell + 0.1, 0.02, rows * cell + 0.1),
        new THREE.MeshBasicMaterial({ color: 0x1e2a44, transparent: true, opacity: 0.55 }));
      plane.position.set(p.x, p.y - 0.01, p.z);
      plane.userData = { t, level: li };
      scene.add(plane);
      pickPlanes.push(plane);
    }
  });

  // ---------------------------------------------------------------- labels
  const lensLabels = [];
  trace.tokens.forEach((tk, t) => {
    const lb = S.label(tk.text.replace(/ /g, '·').replace(/\n/g, '↵'), 'tokenlbl', [t * DX, -0.55, 0.6]);
    scene.add(lb);
  });
  const rowLabels = [];
  const fmtN = (n) => (n >= 100 ? n.toFixed(0) : n >= 1 ? n.toFixed(1) : n.toFixed(2));
  levels.forEach((lv, li) => {
    const short = li === 0 ? 'embed' : `L${lv.layer + 1} ${lv.kind === 'attn' ? 'attn' : 'MLP'}`;
    const rl = S.label(`${short} ‖x‖≈${fmtN(lv.meanNorm)}`, 'stage', [-3.9, li * DY + 0.1, 0]);
    rl.userData.level = li;
    rowLabels.push(rl);
    scene.add(rl);
    if (li === 0) return;
    for (let t = 0; t < T; t++) {
      const top = lv.lens[t][0];
      const lb = S.label(`${top.text.replace(/ /g, '·')} ${Math.round(top.p * 100)}%`, 'lens', [t * DX + 0.55, li * DY + 0.5, -0.5]);
      lb.element.style.opacity = String(0.35 + 0.65 * top.p);
      lb.userData.level = li;
      lb.userData.t = t;
      scene.add(lb);
      lensLabels.push(lb);
    }
  });
  // final prediction above the stack (the probability is shown for the last column only, to avoid overlap)
  trace.next.forEach((cands, t) => {
    const top = cands[0];
    const txt = t === T - 1 ? `→ ${top.text.replace(/ /g, '·')}  ${Math.round(top.p * 100)}%` : `→${top.text.replace(/ /g, '·')}`;
    const lb = S.label(txt, 'tokenlbl', [t * DX, NL * DY + 0.1 + (t % 2) * 0.45, 0]);
    lb.element.title = `${Math.round(top.p * 100)}%`;
    lb.element.style.borderColor = '#5cc8ff';
    lb.userData.level = NL;
    lb.userData.pred = true;
    scene.add(lb);
    lensLabels.push(lb);
  });

  // ---------------------------------------------------------------- residual "beams" (sub-layer write strength)
  const beamGroup = new THREE.Group();
  scene.add(beamGroup);
  // one log scale for every beam in the stack: width ~ log10(‖Δx‖)
  const allW = trace.layers.flatMap(ly => [...ly.attn_out_norm, ...ly.mlp_out_norm]).filter(v => v > 0);
  const lmin = Math.log10(Math.min(...allW)), lmax = Math.log10(Math.max(...allW));
  const beamScale = (v) => (v > 0 && lmax > lmin ? (Math.log10(v) - lmin) / (lmax - lmin) : 0);
  trace.layers.forEach((ly, l) => {
    for (let t = 0; t < T; t++) {
      for (const [which, norms, from] of [['attn', ly.attn_out_norm, 2 * l], ['mlp', ly.mlp_out_norm, 2 * l + 1]]) {
        const s = beamScale(norms[t]);
        const g = new THREE.CylinderGeometry(0.02 + 0.09 * s, 0.02 + 0.09 * s, DY - 0.1, 8);
        const m = new THREE.MeshBasicMaterial({ color: BEAM_COLORS[which], transparent: true, opacity: 0.12 + 0.55 * s, depthWrite: false });
        const c = new THREE.Mesh(g, m);
        const p = posOf(t, from);
        c.position.set(p.x - (cols * cell) / 2 - 0.12, p.y + DY / 2, p.z);
        c.userData.level = from + 1;
        beamGroup.add(c);
      }
    }
  });

  // ---------------------------------------------------------------- attention arcs
  let arcGroup = new THREE.Group();
  scene.add(arcGroup);
  const arcState = { head: 'all', query: null, layer: null };
  function buildArcs() {
    scene.remove(arcGroup);
    arcGroup.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); });
    arcGroup = new THREE.Group();
    trace.layers.forEach((ly, l) => {
      if (arcState.layer !== null && arcState.layer !== l) return;
      const H = ly.attn.length;
      const heads = arcState.head === 'all' ? [...Array(H).keys()] : [arcState.head];
      const pos = [], colr = [];
      for (const h of heads) {
        const hc = new THREE.Color(HEAD_COLORS[h % HEAD_COLORS.length]);
        for (let i = 0; i < T; i++) {
          if (arcState.query !== null && arcState.query !== i) continue;
          for (let j = 0; j <= i; j++) {
            let w = ly.attn[h][i][j];
            if (arcState.head === 'all') w /= Math.sqrt(H);
            if (w < 0.04) continue;
            const a = posOf(j, 2 * l), b = posOf(i, 2 * l + 1);
            a.z += 0.5; b.z += 0.5;
            const mid = a.clone().lerp(b, 0.5);
            mid.z += 0.6 + 0.25 * (i - j);
            mid.y += 0.15;
            const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
            const pts = curve.getPoints(14);
            const bright = Math.min(1, w * (arcState.query !== null ? 1.6 : 1.1));
            for (let s = 0; s < pts.length - 1; s++) {
              pos.push(pts[s].x, pts[s].y, pts[s].z, pts[s + 1].x, pts[s + 1].y, pts[s + 1].z);
              for (let r = 0; r < 2; r++) colr.push(hc.r * bright, hc.g * bright, hc.b * bright);
            }
          }
        }
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      g.setAttribute('color', new THREE.Float32BufferAttribute(colr, 3));
      const seg = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
      seg.userData.level = 2 * l + 1;
      arcGroup.add(seg);
    });
    scene.add(arcGroup);
    applyReveal();
  }

  // ---------------------------------------------------------------- selection
  const sel = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(cols * cell + 0.2, 0.5, rows * cell + 0.2)),
    new THREE.LineBasicMaterial({ color: 0xffffff }));
  sel.visible = false;
  scene.add(sel);
  function select(t, level) {
    const p = posOf(t, level);
    sel.position.set(p.x, p.y + 0.2, p.z);
    sel.visible = true;
    focusT = t; applyReveal();
    onSelect?.({ t, level, info: levels[level] });
  }
  S.renderer.domElement.addEventListener('click', (e) => {
    const hit = S.pick(e, pickPlanes);
    if (hit) select(hit.object.userData.t, hit.object.userData.level);
  });

  // ---------------------------------------------------------------- reveal animation (play the forward pass)
  let reveal = NL + 1, playing = false;
  function applyReveal() {
    const R = reveal;
    plateMeshes.forEach((m, li) => {
      const f = Math.max(0, Math.min(1, R - li));
      m.visible = f > 0.02;
      m.material.transparent = f < 1;
      m.material.opacity = f;
    });
    pickPlanes.forEach(p => { p.visible = p.userData.level < R; });
    beamGroup.children.forEach(c => { c.visible = c.userData.level < R + 0.5; });
    arcGroup.children.forEach(c => { c.visible = c.userData.level < R + 0.3; });
    lensLabels.forEach(lb => {
      if (lb.userData.pred) { lb.visible = showPredictions && lb.userData.level < R; return; }
      const col = lb.userData.t === T - 1 || lb.userData.t === focusT;
      lb.visible = showLensState && col && lb.userData.level < R;
    });
    rowLabels.forEach(lb => { lb.visible = lb.userData.level < R; });
  }
  let showLensState = showLens, focusT = -1;
  S.onFrame((dt) => {
    if (!playing) return;
    reveal += dt * 1.6;
    if (reveal >= NL + 1) { reveal = NL + 1; playing = false; }
    applyReveal();
  });

  // ---------------------------------------------------------------- camera: fit the whole stack (row labels on
  // the left, prediction labels on top) into the view for this container's aspect ratio
  function fitCamera() {
    const x0 = -6.2, x1 = (T - 1) * DX + 1.6, y0 = -0.9, y1 = NL * DY + 1.0;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const halfW = (x1 - x0) / 2, halfH = (y1 - y0) / 2;
    const tanV = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const dist = 1.12 * Math.max(halfH / tanV, halfW / (tanV * camera.aspect)) + 1.5;
    const dir = new THREE.Vector3(0.22, 0.12, 1).normalize();
    camera.position.set(cx + dir.x * dist, cy + dir.y * dist, dir.z * dist);
    controls.target.set(cx, cy, 0);
    camera.updateProjectionMatrix();
  }
  fitCamera();
  buildArcs();

  return {
    ...S,
    play() { reveal = 0; playing = true; applyReveal(); },
    setHead(h) { arcState.head = h; buildArcs(); },
    /** Show only the arcs INTO position q, in one layer (or all layers when layer is null). null = all. */
    setQuery(q, layer = null) { arcState.query = q; arcState.layer = q === null ? null : layer; buildArcs(); },
    fitCamera,
    setLens(on) { showLensState = on; applyReveal(); },
    select,
    levels,
  };
}
