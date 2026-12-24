import { Vector3, WebGPURenderer } from 'three/webgpu';
import { Sound } from './audio';
import type { Look } from './core/gaze';
import { deviceOf } from './core/glow';
import { Walker } from './core/walker';
import { BridgeScene, SHOTS, type Quality } from './scenes/bridge';
import { loadCarvings } from './scenes/bridge/carvings';
import { BAY, LAMP_X, LAMP_Y } from './scenes/bridge/layout';

declare global { interface Window { vantage?: Record<string, unknown> } }

/** ?px= megapixels drawn, ?flakes= ?fog= ?steps= ?msaa= quality, ?look=eyes|video (V switches), ?strange=hush,above odd things, ?storm=0 no lightning, ?strike= metres off every one is, ?mood= which hill to start on, ?test hands the page to scripts/shoot.mjs. */
const query = new URLSearchParams(location.search);
const num = (k: string, d: number) => (query.has(k) ? Number(query.get(k)) : d);

function stage(name: string): void { window.vantage = { stage: name }; }

function fail(message: string): void {
  const el = document.getElementById('fail')!;
  el.textContent = message;
  el.style.display = 'grid';
  window.vantage = { error: message };
}

async function main(): Promise<void> {
  stage('adapter');
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return fail('This place needs WebGPU, which this browser does not offer on this machine.');
  stage('renderer');
  const renderer = new WebGPURenderer({ antialias: false, powerPreference: 'high-performance' });
  let lost = false;
  renderer.onDeviceLost = (info) => {
    lost = true;
    console.error('GPU connection lost:', info.message);
    fail('The connection to the graphics card was lost. Reload to come back. On a laptop with two graphics chips, open it with "pnpm play".');
  };
  const device = renderer.init().then(() => deviceOf(renderer));
  const carvings = await loadCarvings(device);
  renderer.setClearColor(0x000000, 0);
  stage('building');
  const quality: Quality = { flakes: num('flakes', 520000), fogScale: num('fog', 0.5), fogSteps: num('steps', 22), samples: num('msaa', 4) };
  const scene = new BridgeScene(renderer, quality, carvings);
  let look: Look = query.get('look') === 'video' ? 'video' : 'eyes';
  scene.look = look;
  scene.strange.set(query.get('strange') ?? '');
  scene.view.moods.stage.value = num('mood', 0);
  scene.view.storm.on = query.get('storm') !== '0' && !query.has('test');
  scene.view.storm.fixed = num('strike', 0);
  if (query.has('test')) {
    const { expose } = await import('./core/testing');
    window.vantage = expose(renderer, scene, SHOTS, adapter.info.vendor, look);
    return;
  }

  document.body.appendChild(renderer.domElement);
  const walker = new Walker(scene.camera, scene.ground, renderer.domElement);
  const sound = new Sound(renderer.domElement, { bay: BAY, x: LAMP_X, height: LAMP_Y });
  walker.onStep = (s) => { scene.step(s); sound.step(s); };
  // Lightning counts to the right, the walker to the left.
  scene.view.storm.onThunder = (distance, bearing, power) => sound.thunder(distance, -bearing, power);
  scene.strange.onHill = () => sound.toll(1.1, scene.view.moods.sound.key);
  scene.onFollowed = (s) => sound.follow(s);
  walker.look = look;
  addEventListener('keydown', (e) => {
    if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'KeyC') scene.view.moods.next(walker.position.z);
    if (/^Digit[1-9]$/.test(e.code)) scene.strange.toggle(Number(e.code[5]) - 1);
    if (e.code === 'KeyL') scene.view.storm.strike(undefined, -walker.yaw);
    if (e.code !== 'KeyV') return;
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
  walker.place(...SHOTS.hero);

  const still = new Vector3();
  let frame = 0, last = performance.now(), clock = 20;
  void renderer.setAnimationLoop((now: number) => {
    if (lost) return;
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    clock += dt;
    walker.update(dt);
    scene.render(clock, frame++, document.hidden ? still : walker.velocity, walker);
    const { lean, gust } = scene.heard;
    sound.lean(lean);
    sound.update(walker, gust);
    window.vantage = { frame, adapter: adapter.info.vendor, at: walker.position.toArray() };
  });
}

main().catch((e: unknown) => { console.error(e); fail('Something went wrong while building this place.'); });
