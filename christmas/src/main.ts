import { Vector3, WebGPURenderer } from 'three/webgpu';
import { Sound } from './audio';
import type { Look } from './core/gaze';
import { deviceOf } from './core/glow';
import { Walker } from './core/walker';
import { Christmas, type Quality, SHOTS } from './world';
import { loadWorld } from './world/data';

declare global { interface Window { vantage?: Record<string, unknown> } }

/** ?px= megapixels drawn, ?flakes= ?fog= ?steps= ?msaa= quality, ?look=eyes|video|wide (V and Shift+V switch), ?at= a named view to start from, ?test hands the page to scripts/shoot.mjs. */
const query = new URLSearchParams(location.search);
const num = (k: string, d: number) => (query.has(k) ? Number(query.get(k)) : d);

function fail(message: string): void {
  const el = document.getElementById('fail')!;
  el.textContent = message;
  el.style.display = 'grid';
  window.vantage = { error: message };
}

async function main(): Promise<void> {
  window.vantage = { stage: 'adapter' };
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return fail('This place needs WebGPU, which this browser does not offer on this machine.');
  const renderer = new WebGPURenderer({ antialias: false, powerPreference: 'high-performance' });
  let lost = false, onLost = () => {};
  renderer.onDeviceLost = (info) => {
    lost = true;
    onLost();
    console.error('GPU connection lost:', info.message);
    fail('The connection to the graphics card was lost. Reload to come back. On a laptop with two graphics chips, open it with "pnpm play".');
  };
  const device = renderer.init().then(() => deviceOf(renderer)), world = await loadWorld(device);
  renderer.setClearColor(0x000000, 0);
  window.vantage = { stage: 'building' };
  const quality: Quality = { flakes: num('flakes', 300000), fogScale: num('fog', 0.5), fogSteps: num('steps', 20), samples: num('msaa', 4) };
  const scene = new Christmas(renderer, quality, world);
  let look: Look = /^(video|wide)$/.test(query.get('look') ?? '') ? 'video' : 'eyes', wide = query.get('look') === 'wide';
  scene.wide = wide;
  scene.look = look;
  if (query.has('test')) {
    const { expose } = await import('./core/testing');
    window.vantage = expose(renderer, scene, SHOTS, adapter.info.vendor, look);
    return;
  }

  // Comes up out of the dark, once there is something to see.
  const { style } = renderer.domElement;
  style.opacity = '0'; style.transition = 'opacity 4.5s cubic-bezier(0.4, 0, 0.3, 1)';
  document.body.appendChild(renderer.domElement);
  const walker = new Walker(scene.camera, scene.ground, renderer.domElement);
  const sound = new Sound(renderer.domElement, { tile: world.head.tile, sources: world.head.sounds });
  walker.onStep = (s) => { scene.step(s); sound.step(s, scene.under(s.x, s.z)); };
  scene.power.onCut = () => sound.cut();
  scene.power.onLull = () => scene.omen.pass(scene.view.eye.value, walker.yaw);
  onLost = () => { sound.dispose(); walker.dispose(); };
  scene.power.onBack = (circuit) => sound.back(circuit);
  scene.omen.onPass = (from, seconds) => sound.bells(from, seconds);
  walker.look = look;
  addEventListener('keydown', (e) => {
    if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'Digit1') scene.power.cut(Math.floor(performance.now()));
    if (e.code === 'Digit2') scene.omen.pass(scene.view.eye.value, walker.yaw);
    if (e.code !== 'KeyV') return;
    // V takes the camcorder up, the way it was last held, and puts it down. With Shift it fills the page, or goes back between its bars.
    if (e.shiftKey) scene.wide = wide = look === 'eyes' || !wide;
    if (e.shiftKey && look === 'video') return;
    look = look === 'eyes' ? 'video' : 'eyes';
    scene.look = walker.look = look;
  });
  const megapixels = num('px', 1.6);
  const resize = () => {
    const w = innerWidth, h = innerHeight;
    renderer.setPixelRatio(Math.min(devicePixelRatio, Math.sqrt((megapixels * 1e6) / (w * h))));
    renderer.setSize(w, h);
    scene.resize(w / h);
  };
  addEventListener('resize', resize);
  resize();
  walker.place(...(SHOTS[query.get('at') ?? 'hero'] ?? SHOTS.hero));

  const still = new Vector3();
  let frame = 0, last = performance.now(), clock = 20;
  void renderer.setAnimationLoop((now: number) => {
    if (lost) return;
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    clock += dt;
    walker.update(dt);
    scene.render(clock, frame++, document.hidden ? still : walker.velocity, walker);
    sound.update(walker, scene.gust, scene.under(walker.position.x, walker.position.z), scene.cover(walker.position), (c) => scene.power.up[c] ?? 1);
    if (frame === 8) style.opacity = '1';
    window.vantage = { frame, adapter: adapter.info.vendor, at: walker.position.toArray() };
  });
}

main().catch((e: unknown) => { console.error(e); fail('Something went wrong while building this place.'); });
