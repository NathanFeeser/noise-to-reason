// Shared Three.js scaffolding: renderer, camera, orbit controls, HTML labels, resize, cleanup.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/CSS2DRenderer.js';
import { onDispose } from '../ui.js';

export { THREE, CSS2DObject };

export function createScene(container, { fov = 45, near = 0.1, far = 500, autoRotate = false } = {}) {
  const w = container.clientWidth || 800, hgt = container.clientHeight || 500;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(w, hgt);
  container.append(renderer.domElement);
  const labels = new CSS2DRenderer();
  labels.setSize(w, hgt);
  Object.assign(labels.domElement.style, { position: 'absolute', top: '0', left: '0', pointerEvents: 'none' });
  container.append(labels.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(fov, w / hgt, near, far);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.autoRotate = autoRotate;
  controls.autoRotateSpeed = 0.6;
  scene.add(new THREE.AmbientLight(0xffffff, 0.75));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4);
  sun.position.set(8, 20, 14);
  scene.add(sun);

  const frameFns = [];
  let raf = 0, alive = true;
  let last = performance.now();
  function loop() {
    if (!alive) return;
    raf = requestAnimationFrame(loop);
    const now = performance.now();
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;
    for (const f of frameFns) f(dt);
    controls.update();
    renderer.render(scene, camera);
    labels.render(scene, camera);
  }
  loop();

  const ro = new ResizeObserver(() => {
    const W = container.clientWidth, H = container.clientHeight;
    if (!W || !H) return;
    camera.aspect = W / H; camera.updateProjectionMatrix();
    renderer.setSize(W, H); labels.setSize(W, H);
  });
  ro.observe(container);

  // stop auto-rotate once the user grabs the scene
  renderer.domElement.addEventListener('pointerdown', () => { controls.autoRotate = false; });

  function dispose() {
    alive = false;
    cancelAnimationFrame(raf);
    ro.disconnect();
    scene.traverse((o) => {
      o.geometry?.dispose?.();
      if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach(m => m.dispose());
    });
    renderer.dispose();
    renderer.domElement.remove();
    labels.domElement.remove();
  }
  onDispose(dispose);

  const raycaster = new THREE.Raycaster();
  function pick(event, objects) {
    const r = renderer.domElement.getBoundingClientRect();
    const p = new THREE.Vector2(((event.clientX - r.left) / r.width) * 2 - 1, -((event.clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(p, camera);
    return raycaster.intersectObjects(objects, false)[0] || null;
  }

  function label(text, cls = '', pos = [0, 0, 0]) {
    const div = document.createElement('div');
    div.className = `lbl3d nomath ${cls}`;
    div.textContent = text;
    const o = new CSS2DObject(div);
    o.position.set(...pos);
    return o;
  }

  return { THREE, scene, camera, renderer, controls, onFrame: (f) => frameFns.push(f), dispose, pick, label };
}

export function hexToColor(c) { return new THREE.Color(c); }
