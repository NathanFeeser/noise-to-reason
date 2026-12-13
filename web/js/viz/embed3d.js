// 3-D scatter of the token-embedding table (PCA). Points glide between checkpoints.
// Coordinates arrive already projected on fixed PCA axes and scaled so the final pretraining checkpoint's
// (seen) tokens fill [-1, 1]; we draw that extent as a faint box with full ± axes through the origin.
import { createScene, THREE } from './scene3d.js';

export const KIND_COLORS = {
  digit: '#ff9f43', color: '#f472b6', name: '#4ade80', animal: '#fbbf24', word: '#5cc8ff',
  piece: '#64748b', punct: '#e2e8f0', special: '#9b8cff',
};
const UNUSED_COLOR = '#475569';
const AXIS_COLORS = ['#ff6b6b', '#4ade80', '#5cc8ff'];

export function embed3d(container, points, { labelKinds = ['digit', 'color', 'name', 'animal', 'word', 'punct', 'special'], onPick, onClear, explainedVar = null } = {}) {
  const S = createScene(container, { autoRotate: true });
  const { scene, camera, controls } = S;
  const R = 6;
  let zoom = 1, center = new THREE.Vector3(), showUnused = false, hl = null;
  const geo = new THREE.SphereGeometry(0.09, 10, 8);
  const objs = points.map((p) => {
    const col = p.used === false ? UNUSED_COLOR : (KIND_COLORS[p.kind] || '#888');
    const m = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: col, emissive: col, emissiveIntensity: 0.35 }));
    m.userData = { p, raw: new THREE.Vector3(...p.xyz), target: new THREE.Vector3() };
    m.userData.target.copy(m.userData.raw).multiplyScalar(R);
    m.position.copy(m.userData.target);
    scene.add(m);
    if (p.used !== false && labelKinds.includes(p.kind)) {
      const lb = S.label(p.text.replace(/ /g, '·'), 'pt', [0, 0.22, 0]);
      lb.element.style.color = KIND_COLORS[p.kind];
      m.add(lb);
    }
    return m;
  });

  // extent of the final checkpoint's seen tokens: a faint box, plus full (±) axes through the origin
  const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(2 * R, 2 * R, 2 * R)),
    new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.18 }));
  scene.add(box);
  for (let a = 0; a < 3; a++) {
    const from = [0, 0, 0], to = [0, 0, 0];
    from[a] = -R; to[a] = R;
    const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...from), new THREE.Vector3(...to)]);
    scene.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: AXIS_COLORS[a], transparent: true, opacity: 0.45 })));
    const pct = explainedVar ? ` · ${(100 * explainedVar[a]).toFixed(1)}% of variance` : '';
    const endPos = [0, 0, 0]; endPos[a] = R * 1.08;
    const lbPlus = S.label(`+PC${a + 1}${pct}`, 'axis', endPos);
    lbPlus.element.style.color = AXIS_COLORS[a];
    scene.add(lbPlus);
    const negPos = [0, 0, 0]; negPos[a] = -R * 1.08;
    const lbMinus = S.label(`−PC${a + 1}`, 'axis', negPos);
    lbMinus.element.style.color = AXIS_COLORS[a];
    scene.add(lbMinus);
  }
  // the origin (average embedding) is explained in the text above the canvas; a small marker avoids covering points
  const origin = new THREE.Mesh(new THREE.SphereGeometry(0.06 * R / 6, 12, 8), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.5 }));
  scene.add(origin);

  camera.position.set(R * 1.85, R * 1.25, R * 2.2);
  controls.target.set(0, 0, 0);
  const baseDist = camera.position.length();
  let wantDist = null;  // when set, the camera glides (along its current direction) to this distance

  // never-seen tokens collapse to one spot, often far outside the box: label that spot so it can be found
  const unusedObjs = objs.filter(o => o.userData.p.used === false);
  const unusedAnchor = new THREE.Object3D();
  const unusedLabel = S.label(`${unusedObjs.length} never-seen tokens`, 'pt', [0, 0.45, 0]);
  unusedLabel.element.style.color = '#94a3b8';
  unusedLabel.element.style.fontWeight = '600';
  unusedAnchor.add(unusedLabel);
  scene.add(unusedAnchor);

  // pull the camera back just enough to include every visible point (never closer than the default view)
  // Only acts when the needed framing changes, so scrubbing checkpoints doesn't undo the user's own zoom.
  let lastNeed = 1;
  function reframe() {
    let far = R;
    for (const o of objs) if (o.visible) far = Math.max(far, o.userData.target.length());
    // distance at which a sphere of radius `far` fits the narrower of the two fields of view (canvases can be tall and thin)
    const halfV = THREE.MathUtils.degToRad(camera.fov / 2), halfH = Math.atan(Math.tan(halfV) * camera.aspect);
    const need = Math.max(1, (far * 1.1) / Math.sin(Math.min(halfV, halfH)) / baseDist);
    if (Math.abs(need - lastNeed) > 0.05 * lastNeed) wantDist = baseDist * need;
    lastNeed = need;
  }

  function applyVisibility() {
    const set = hl ? new Set(hl.ids) : null;
    for (const o of objs) {
      const p = o.userData.p;
      const visible = p.used !== false || showUnused;
      o.visible = visible;
      const on = !set || set.has(p.id);
      const focus = hl && p.id === hl.focus;
      o.scale.setScalar(set ? (focus ? 3 : on ? 2.2 : 1) : 1);
      o.material.transparent = !on; o.material.opacity = on ? 1 : 0.3;
      o.children.forEach(c => {
        c.element.style.opacity = on ? 1 : 0.38;
        c.element.style.fontWeight = focus ? '700' : '';
      });
    }
    unusedAnchor.visible = showUnused && unusedObjs.length > 0;
  }
  applyVisibility();

  S.onFrame((dt) => {
    const k = 1 - Math.pow(0.002, dt);
    for (const o of objs) o.position.lerp(o.userData.target, k);
    if (unusedAnchor.visible) {
      unusedAnchor.position.set(0, 0, 0);
      for (const o of unusedObjs) unusedAnchor.position.add(o.position);
      unusedAnchor.position.multiplyScalar(1 / unusedObjs.length);
    }
    if (wantDist != null) {
      const off = camera.position.clone().sub(controls.target);
      const d = off.length(), nd = d + (wantDist - d) * k;
      camera.position.copy(controls.target).add(off.multiplyScalar(nd / d));
      if (Math.abs(nd - wantDist) < 0.01 * wantDist) wantDist = null;
    }
  });
  S.renderer.domElement.addEventListener('wheel', () => { wantDist = null; }, { passive: true });  // the user's own zoom wins
  // A click picks a point. Clicking the picked point again, or empty space, clears the selection.
  // Dragging to orbit also ends in a "click" event, so ignore any click where the pointer moved.
  let downAt = null;
  S.renderer.domElement.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; });
  S.renderer.domElement.addEventListener('click', (e) => {
    if (downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;
    const hit = S.pick(e, objs.filter(o => o.visible));
    if (hit && !(hl && hit.object.userData.p.id === hl.focus)) onPick?.(hit.object.userData.p);
    else if (hl) onClear?.();
  });

  const retarget = () => { for (const o of objs) o.userData.target.copy(o.userData.raw).sub(center).multiplyScalar(R * zoom); };

  return {
    ...S,
    /** New coordinates for the same tokens (another checkpoint). view = {zoom, center}: shown = (xyz - center) * zoom. */
    update(newPoints, view = null) {
      if (view) { zoom = view.zoom; center.set(...view.center); }
      const byId = new Map(newPoints.map(p => [p.id, p]));
      for (const o of objs) {
        const p = byId.get(o.userData.p.id);
        if (p) o.userData.raw.set(...p.xyz);
      }
      retarget();
      reframe();
    },
    setView(view) { zoom = view.zoom; center.set(...view.center); retarget(); reframe(); },
    setShowUnused(v) { showUnused = v; applyVisibility(); reframe(); },
    /** Where the never-seen cluster is drawn, in box half-widths from the origin (null if none). */
    unusedSpot() {
      if (!unusedObjs.length) return null;
      const c = new THREE.Vector3();
      for (const o of unusedObjs) c.add(o.userData.target);
      return c.multiplyScalar(1 / unusedObjs.length / R).toArray();
    },
    /** Enlarge `ids` (the picked token = focus, plus its neighbors) and fade everything else. Empty = reset. */
    highlight(ids, focus = null) { hl = ids && ids.length ? { ids, focus } : null; applyVisibility(); },
  };
}
