import { Vector3, WebGPURenderer } from 'three/webgpu';
import { Sound, heard } from './audio';
import type { Look } from './core/gaze';
import { deviceOf } from './core/glow';
import { Walker } from './core/walker';
import { Christmas, type Quality, SHOTS } from './world';
import { fitting } from './world/camcorder';
import { loadWorld } from './world/data';
import { Outage } from './world/outage';

declare global { interface Window { vantage?: Record<string, unknown> } }

/** ?px= megapixels drawn, ?flakes= ?fog= ?steps= ?msaa= quality, ?look=eyes|video|wide (V and Shift+V switch; what was last chosen is kept), ?zoom= 0 to 1 for pictures, ?at= a named view to start from, ?test hands the page to scripts/shoot.mjs, ?film to scripts/film.mjs. */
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
  const renderer = new WebGPURenderer({ antialias: false, powerPreference: 'high-performance', reversedDepthBuffer: query.has('newdepth') });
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
  // The camcorder, over the whole page, unless the address or the last visit says otherwise.
  const KEPT = 'vantage-christmas-look', asked = query.get('look') ?? (query.has('test') || query.has('film') ? 'eyes' : localStorage.getItem(KEPT) ?? 'wide');
  let look: Look = asked === 'eyes' ? 'eyes' : 'video', wide = asked !== 'video';
  scene.wide = wide;
  if (query.has('age')) scene.optics.age.value = num('age', 99);
  if (query.has('zoom')) scene.optics.zoom.at = num('zoom', 0);
  scene.look = look;
  // Where pictures are taken everything is there from the start.
  if (query.has('film') || query.has('test')) await scene.furnish();
  if (query.has('film')) {
    const { rig } = await import('./core/film');
    window.vantage = rig(renderer, scene, world, adapter.info.vendor);
    return;
  }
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
  const sound = new Sound(renderer.domElement, heard(world));
  walker.onStep = (s) => { scene.step(s); sound.step(s, scene.under(s.x, s.z), scene.surface(s.x, s.z)); };
  scene.power.onCut = () => sound.cut();
  scene.power.onLull = () => scene.omen.pass(scene.view.eye.value, walker.yaw);
  // The power goes once or twice by itself, too: ?cut= says after how many seconds outside.
  const outage = new Outage(() => scene.power.cut(Math.floor(performance.now()), 1, scene.deeds.watched(walker.position)), query.has('cut') ? num('cut', 0) : undefined);
  if (query.has('been')) scene.visited();
  onLost = () => { sound.dispose(); walker.dispose(); };
  // Once he has been, midnight can come: a bell far off, and the date on the tape turns with its first stroke. A telephone that is about to ring goes first.
  let midnight = Infinity;
  scene.onGone = () => { if (midnight === Infinity && !query.has('been')) midnight = performance.now() + 5000; };
  scene.power.onBack = (circuit) => sound.back(circuit);
  scene.onDeed = (house, name) => sound.deed(house, name);
  scene.omen.onPass = (from, seconds) => sound.bells(from, seconds);
  walker.look = look;
  const keep = () => localStorage.setItem(KEPT, look === 'eyes' ? 'eyes' : wide ? 'wide' : 'video');
  addEventListener('keydown', (e) => {
    if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'Digit1' && !scene.power.dark) { scene.power.cut(Math.floor(performance.now()), 1, scene.deeds.watched(walker.position)); outage.happened(); }
    // The little lamp on top of the camcorder.
    if (e.code === 'KeyL') { scene.lamp = !scene.lamp; sound.click(scene.lamp); }
    if (e.code === 'Digit2') scene.omen.pass(scene.view.eye.value, walker.yaw);
    if (e.code !== 'KeyV') return;
    // V takes the camcorder up, the way it was last held, and puts it down. With Shift it fills the page, or goes back between its bars.
    if (e.shiftKey) scene.wide = wide = look === 'eyes' || !wide;
    if (e.shiftKey && look === 'video') return keep();
    look = look === 'eyes' ? 'video' : 'eyes';
    scene.look = walker.look = look;
    if (look === 'video') scene.optics.roll();
    sound.camcorder(look === 'video');
    keep();
  });
  const { zoom } = scene.optics;
  zoom.onEnd = (which) => sound.zoomEnd(which);
  sound.camcorder(look === 'video');
  addEventListener('wheel', (e) => {
    e.preventDefault();
    // A mouse wheel comes in clicks of about 100, a touchpad in crumbs.
    if (look === 'video') zoom.press(-Math.max(-3, Math.min(3, e.deltaY / (e.deltaMode ? 3 : 100))));
  }, { passive: false });
  const megapixels = num('px', 1.6);
  const resize = () => {
    const w = innerWidth, h = innerHeight;
    const ratio = Math.min(devicePixelRatio, Math.sqrt((megapixels * 1e6) / (w * h)));
    renderer.setPixelRatio(ratio * fitting(h * ratio));
    renderer.setSize(w, h);
    scene.resize(w / h);
  };
  addEventListener('resize', resize);
  resize();
  walker.place(...(SHOTS[query.get('at') ?? 'hero'] ?? SHOTS.hero));

  const still = new Vector3();
  let furnished = false;
  // While the page is worked on: which frames came late, and why (scripts/lag.mjs).
  let lag: ((now: number) => void) | null = null;
  if (import.meta.env.DEV && !query.has('nolag')) {
    const { watchLag } = await import('./core/lag'), { D, W, way } = await import('./world/layout');
    lag = watchLag({ walker, scene, sound, device: (renderer.backend as unknown as { device: GPUDevice }).device, look: () => look, ready: () => furnished, where: (x, z) => { const l = world.head.lots.map((o) => ({ name: o.name, d: Math.hypot(way(x, o.x, W), way(z, o.z, D)) })).reduce((a, b) => (b.d < a.d ? b : a)); return l.d < 18 ? l.name : 'street'; } });
  }
  let frame = 0, last = performance.now(), clock = 20;
  // Sixty pictures a second, also on a screen that would take a hundred: what is drawn beyond that only heats the card, until it slows itself down to half and everything stutters. ?fps=0 draws all the screen takes.
  const every = num('fps', 60) > 0 ? 1000 / num('fps', 60) : 0;
  let due = 0;
  void renderer.setAnimationLoop((now: number) => {
    if (lost) return;
    // A screen's own beat wavers by a little; and after a pause nothing is made up for.
    if (every && now < due - 1.5) return;
    due = Math.max(due + every, now);
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    clock += dt;
    walker.times = look === 'video' ? zoom.times : 1;
    walker.update(dt);
    scene.power.held = sound.calling;
    // Without sound it waits a minute for some, and then comes in silence.
    if (midnight > 0 && !document.hidden && performance.now() > midnight && !sound.calling && (sound.tolls || performance.now() > midnight + 6e4)) { midnight = 0; scene.midnight(() => sound.twelve()); }
    outage.update(document.hidden ? 0 : dt, scene.indoors(walker.position) ? 1 : scene.inside, scene.cover(walker.position), scene.power.dark);
    scene.render(clock, frame++, document.hidden ? still : walker.velocity, walker);
    sound.update(walker, scene.gust, scene.under(walker.position.x, walker.position.z), scene.cover(walker.position), (c) => scene.power.up[c] ?? 1);
    sound.zoom(look === 'video' ? zoom.speed : 0); sound.focus(look === 'video' ? scene.optics.searching : 0); sound.inside(scene.inside); sound.engine(scene.engine);
    if (frame === 8) void scene.furnish(() => new Promise((r) => { requestAnimationFrame(r); })).then(() => { furnished = true; }, (e: unknown) => console.error('A house stays empty:', e));
    if (frame === 8) { style.opacity = '1'; if (look === 'video') scene.optics.age.value = -1.4; }
    window.vantage = { frame, furnished, adapter: adapter.info.vendor, at: walker.position.toArray() };
    lag?.(now);
    // For scripts/doors.mjs, which walks out of every house and looks for frames that come late.
    if (query.has('probe')) Object.assign(window, { probe: { walker, scene, sound } });
  });
}

main().catch((e: unknown) => { console.error(e); fail('Something went wrong while building this place.'); });
