// A 2-parameter loss surface with optimizers racing downhill.
// Real LLM loss surfaces have ~10^9+ dimensions; this toy shows the *dynamics* in 2.
// Drawing choices (stated in the widget's hud): surface height = sqrt of the normalized loss, so the valley floor is
// visible; Adam and Muon-style steps are multiplied by STEP_SCALE so all four optimizers start at a similar speed.
import { createScene, THREE } from './scene3d.js';

export const SURFACES = {
  ravine: {
    name: 'Narrow ravine (ill-conditioned)',
    f: (x, y) => 0.08 * x * x + 2.2 * y * y,
    start: [-2.8, 1.1], range: 3,
  },
  banana: {
    name: 'Banana valley (Rosenbrock)',
    f: (x, y) => { const a = 1, b = 4; const X = x * 0.8, Y = y * 0.8 + 0.6; return 0.12 * ((a - X) ** 2 + b * (Y - X * X) ** 2); },
    start: [-2.4, 1.6], range: 3,
  },
  bumpy: {
    name: 'Two valleys (local minimum)',
    f: (x, y) => 0.12 * (x * x + y * y) - 1.1 * Math.exp(-((x - 1.6) ** 2 + (y - 1.2) ** 2) / 0.9) - 0.75 * Math.exp(-((x + 1.4) ** 2 + (y + 0.6) ** 2) / 0.6) + 0.15 * Math.sin(2.2 * x) * Math.cos(1.7 * y),
    start: [-2.6, -2.4], range: 3,
  },
};

export const OPTIMIZERS = {
  sgd: { name: 'SGD', color: 0xe2e8f0 },
  momentum: { name: 'Momentum', color: 0x4ade80 },
  adam: { name: 'Adam', color: 0xff9f43 },
  muon: { name: 'Muon-style (orthogonalized momentum)', color: 0x9b8cff },
};
export const STEP_SCALE = 0.6;

function grad(f, x, y) {
  const e = 1e-4;
  return [(f(x + e, y) - f(x - e, y)) / (2 * e), (f(x, y + e) - f(x, y - e)) / (2 * e)];
}

export function landscape3d(container, { onStats } = {}) {
  const S = createScene(container);
  const { scene, camera, controls } = S;
  const SCALE = 2.2; // world units per parameter unit
  let surf = SURFACES.ravine, surfMesh = null, wire = null;
  let heightOf = (f) => f;
  const H = (x, y) => heightOf(surf.f(x, y));

  function buildSurface() {
    if (surfMesh) { scene.remove(surfMesh, wire); surfMesh.geometry.dispose(); }
    const n = 140, r = surf.range;
    const g = new THREE.PlaneGeometry(2 * r * SCALE, 2 * r * SCALE, n, n);
    g.rotateX(-Math.PI / 2);
    let fmin = Infinity, fmax = -Infinity;
    const pos = g.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const v = surf.f(pos.getX(i) / SCALE, pos.getZ(i) / SCALE);
      fmin = Math.min(fmin, v); fmax = Math.max(fmax, v);
    }
    heightOf = (v) => 4.2 * Math.sqrt(Math.max(0, (v - fmin) / (fmax - fmin)));
    const colors = [];
    for (let i = 0; i < pos.count; i++) {
      const hgt = heightOf(surf.f(pos.getX(i) / SCALE, pos.getZ(i) / SCALE));
      pos.setY(i, hgt);
      const t = hgt / 4.2;
      const c = new THREE.Color().setHSL(0.62 - 0.55 * t, 0.65, 0.18 + 0.38 * t);
      colors.push(c.r, c.g, c.b);
    }
    g.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    g.computeVertexNormals();
    surfMesh = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide }));
    wire = new THREE.LineSegments(new THREE.WireframeGeometry(g), new THREE.LineBasicMaterial({ color: 0x9fd3ff, transparent: true, opacity: 0.05 }));
    scene.add(surfMesh, wire);
  }

  // ---------------------------------------------------------------- optimizers
  const runners = {};
  for (const [key, o] of Object.entries(OPTIMIZERS)) {
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.13, 16, 12), new THREE.MeshLambertMaterial({ color: o.color, emissive: o.color, emissiveIntensity: 0.4 }));
    const MAXP = 4000;
    const tg = new THREE.BufferGeometry();
    tg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAXP * 3), 3));
    tg.setDrawRange(0, 0);
    const trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ color: o.color }));
    scene.add(ball, trail);
    runners[key] = { ...o, ball, trail, n: 0, MAXP, on: true };
  }
  const hp = { lr: 0.05, beta: 0.9, b1: 0.9, b2: 0.999, speed: 6 };
  let running = false, stepCount = 0, start = [...surf.start];

  function reset(st = start) {
    start = [...st];
    stepCount = 0;
    for (const r of Object.values(runners)) {
      r.p = [...start]; r.v = [0, 0]; r.m = [0, 0]; r.s = [0, 0]; r.n = 0; r.t = 0;
      r.trail.geometry.setDrawRange(0, 0);
      place(r);
    }
  }
  function place(r) {
    const [x, y] = r.p;
    const wy = H(x, y) + 0.12;
    r.ball.position.set(x * SCALE, wy, y * SCALE);
    if (r.n < r.MAXP) {
      r.trail.geometry.attributes.position.setXYZ(r.n, x * SCALE, wy - 0.06, y * SCALE);
      r.n++;
      r.trail.geometry.setDrawRange(0, r.n);
      r.trail.geometry.attributes.position.needsUpdate = true;
    }
  }
  function stepAll() {
    stepCount++;
    for (const [k, r] of Object.entries(runners)) {
      if (!r.on) continue;
      const g = grad(surf.f, r.p[0], r.p[1]);
      let u;
      if (k === 'sgd') u = g;
      else if (k === 'momentum') { r.v = r.v.map((v, i) => hp.beta * v + g[i]); u = r.v; }
      else if (k === 'adam') {
        r.t++; // bias correction uses this optimizer's own step count
        r.m = r.m.map((m, i) => hp.b1 * m + (1 - hp.b1) * g[i]);
        r.s = r.s.map((s, i) => hp.b2 * s + (1 - hp.b2) * g[i] * g[i]);
        const mh = r.m.map(m => m / (1 - hp.b1 ** r.t)), sh = r.s.map(s => s / (1 - hp.b2 ** r.t));
        u = mh.map((m, i) => m / (Math.sqrt(sh[i]) + 1e-8)).map(v => v * STEP_SCALE);
      } else {
        // Muon on a toy: treat the two parameters as the diagonal matrix diag(x, y). Orthogonalizing
        // diag(a, b) gives diag(sign a, sign b): both directions move by the SAME amount per step, whatever
        // their gradient scale. (Real Muon does this for the singular directions of a weight matrix.)
        r.v = r.v.map((v, i) => hp.beta * v + g[i]);
        const nv = r.v.map((v, i) => hp.beta * v + g[i]); // Nesterov look-ahead, as in Muon
        u = nv.map(v => Math.sign(v) * STEP_SCALE);
      }
      r.p = r.p.map((p, i) => Math.max(-surf.range, Math.min(surf.range, p - hp.lr * u[i])));
      place(r);
    }
    onStats?.(Object.fromEntries(Object.entries(runners).map(([k, r]) => [k, { loss: surf.f(...r.p), on: r.on }])), stepCount);
  }
  let acc = 0;
  S.onFrame((dt) => {
    if (!running) return;
    acc += dt * hp.speed * 10;
    while (acc >= 1) { acc -= 1; stepAll(); if (stepCount > 3000) running = false; }
  });
  S.renderer.domElement.addEventListener('dblclick', (e) => {
    const hit = S.pick(e, [surfMesh]);
    if (hit) { reset([hit.point.x / SCALE, hit.point.z / SCALE]); running = true; }
  });

  camera.position.set(7, 8.5, 11);
  controls.target.set(0, 1, 0);
  buildSurface(); reset(surf.start);

  return {
    ...S,
    setSurface(key) { surf = SURFACES[key]; buildSurface(); reset(surf.start); },
    play() { running = true; }, pause() { running = false; },
    reset() { reset(start); },
    step() { stepAll(); },
    hp, runners,
    toggle(k, on) { runners[k].on = on; runners[k].ball.visible = on; runners[k].trail.visible = on; },
  };
}
