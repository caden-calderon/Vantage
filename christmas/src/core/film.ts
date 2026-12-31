import { PerspectiveCamera, RenderTarget, Vector3, type WebGPURenderer } from 'three/webgpu';
import { type Moment, type Trace, score } from '../audio/film';
import { heard } from '../audio/heard';
import type { Christmas } from '../world';
import type { World } from '../world/data';
import type { Look } from './gaze';
import { type Intent, Walker } from './walker';

/**
 * A place, either in the neighborhood as [x, z, up] or on somebody's lot as "house:right,out,up": metres to the right of the front door as tools/plan.py counts it, out from the front (into the house is
 * negative), and up from the ground there.
 */
type Spot = string | [x: number, z: number, up?: number];
/** What is looked at: a place, a fixed [yaw, pitch] as {to}, or where one is going, with so much pitch. */
type Aim = Spot | { to: [yaw: number, pitch: number] } | { way: number };

/** One take: what the hands and feet of whoever holds the camcorder do, by the second. Times below zero happen before the tape runs. */
export interface Take {
  at: Spot;
  seconds: number;
  /** Seconds lived through before the first frame, for the lens, the ears and the walk to settle. */
  warm?: number;
  /** The scene's own clock at the start. */
  clock?: number;
  /** From `t0` to `t1` the view turns to this and then stays on it. The first is where it looks to begin with. */
  look: [t0: number, t1: number, aim: Aim][];
  /** From then on walks through these places, at such a share of a walking pace. */
  go?: [at: number, places: Spot[], pace?: number][];
  /** From then on the rocker is held until the lens stands there, 0 to 1, at such a share of the motor's speed. */
  zoom?: [at: number, to: number, pace?: number][];
  cut?: number;
  /** Share of the usual time until the houses are back. */
  haste?: number;
  omen?: number;
  /** When the one bulb in the empty house goes out on its timer. */
  timer?: number;
  horn?: number;
  /** Seconds the tape has been running at the start: 0 shows it find its track, 0.6 only the date, nothing neither. */
  age?: number;
  /** How high above the usual the lens is held, metres. */
  lift?: number;
}
/** A picture for the wall. `fov` in degrees from top to bottom. */
export interface Still { at: Spot; to: Aim; fov?: number; look?: Look; lift?: number; time?: number; zoom?: number; passes?: number; cut?: number; omen?: number; stops?: number }

const TICK = 1 / 60;
/** Frames on their way to the disk at once. */
const FLYING = 3;
const ease = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * t * (t * (t * 6 - 15) + 10); };
const around = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

export function rig(renderer: WebGPURenderer, scene: Christmas, world: World, adapter: string): Record<string, unknown> {
  const target = new RenderTarget(16, 16, { depthBuffer: false }), still = new Vector3();
  const walker = new Walker(scene.camera, scene.ground, document.createElement('div'));
  scene.fine = Number(new URLSearchParams(location.search).get('fine') ?? 1);
  let job: (() => void) | null = null, lift = 0;
  void renderer.setAnimationLoop(() => job?.());
  /** `many` at a turn: the browser gives sixty turns a second, and a look at a route need not wait for them. */
  const frames = (n: number, draw: (i: number) => void, many = 1) => new Promise<void>((done, fail) => {
    let i = 0;
    const mine = job = () => { for (let k = 0; k < many && job === mine; k++) { try { draw(i++); } catch (e) { job = null; fail(e as Error); return; } if (i >= n) { job = null; done(); } } };
  });
  const size = (w: number, h: number) => { renderer.setPixelRatio(1); renderer.setSize(w, h, false); target.setSize(w, h); scene.resize(w / h); };
  const draw = (time: number, i: number, v: Vector3) => { scene.camera.position.y += lift; renderer.setRenderTarget(target); scene.render(time, i, v, walker); renderer.setRenderTarget(null); };
  const read = async (w: number, h: number) => (await renderer.readRenderTargetPixelsAsync(target, 0, 0, w, h)).buffer as ArrayBuffer;

  const place = (s: Spot): Vector3 => {
    if (typeof s !== 'string') return new Vector3(s[0], scene.ground.height(s[0], s[1]) + (s[2] ?? 0), s[1]);
    const [name, rest] = s.split(':'), lot = world.head.lots.find((l) => l.name === name);
    if (!lot) throw new Error(`Nobody lives at ${name}`);
    const [right, out, up = 0] = rest.split(',').map(Number), c = Math.cos(lot.yaw), n = Math.sin(lot.yaw);
    return new Vector3(lot.x + right * c + out * n, (lot as unknown as { y: number }).y + up, lot.z - right * n + out * c);
  };
  /** Which way to look from where one stands now. */
  const aim = (a: Aim, going: Vector3 | null): [number, number] => {
    if (typeof a === 'object' && 'to' in a) return a.to;
    const p = walker.position;
    if (typeof a === 'object' && 'way' in a) return [going ? Math.atan2(p.x - going.x, p.z - going.z) : walker.yaw, a.way];
    const q = place(a), dx = q.x - p.x, dz = q.z - p.z;
    return [Math.atan2(-dx, -dz), Math.atan2(q.y - (p.y + 1.62 + lift), Math.hypot(dx, dz))];
  };
  const stand = (at: Spot, a: Aim) => { const p = place(at); walker.place(p.x, p.z, 0, 0, p.y); const [yaw, pitch] = aim(a, null); walker.place(p.x, p.z, yaw, pitch, p.y); };

  return {
    ready: true, adapter,

    /** Films a take, handing each frame's pixels to `into` as it is done, and gives back what the ears need. `every` keeps one frame in so many. */
    async take(take: Take, w: number, h: number, into: string, every = 1): Promise<{ frames: number; steps: number; at: number[] }> {
      const { warm = 2.5, clock = 20, look, go = [], zoom = [] } = take, { optics, power, omen } = scene, z = optics.zoom;
      lift = take.lift ?? 0;
      walker.look = scene.look = 'video';
      z.at = zoom[0] && zoom[0][0] < -warm ? zoom[0][1] : 0;
      size(w, h); stand(take.at, look[0][2]);
      // On an upright picture the samples are narrow, and what lies at the bottom is under somebody's buttons.
      if (w < h) scene.tape.mark.value.set(24, 172, 430, 34);
      const trace: Trace = { lead: warm, moments: [], events: [] }, first = -Math.round(warm / TICK), count = Math.round(take.seconds / TICK);
      let t = first * TICK, going: Vector3 | null = null, pace = 1;
      const say = (what: string, value?: unknown) => trace.events.push([t, what, value]);
      walker.onStep = (s) => { scene.step(s); say('step', { step: s, under: scene.under(s.x, s.z), surface: scene.surface(s.x, s.z) }); };
      power.onCut = () => say('cut'); scene.onDeed = (house, name) => say('deed', [house, name]); power.onBack = (c) => say('back', c);
      omen.onPass = (from, seconds) => say('bells', [from, seconds]);
      z.onEnd = (which) => say('end', which);
      const ahead = go.map(([at, places, pace_ = 1]) => ({ at, places: places.map(place), pace: pace_ })), route: Vector3[] = [], sent: Promise<unknown>[] = [];
      const once = (at: number | undefined) => at !== undefined && t >= at && t - TICK < at;
      if (take.timer !== undefined) power.timer = 100 - warm - take.timer;
      let kept = 0, volts = '';

      await frames(count - first, (i) => {
        if (i >= count - first) return;
        t = (first + i) * TICK;
        for (const g of ahead) if (t >= g.at && t - TICK < g.at) { route.splice(0, route.length, ...g.places); pace = g.pace; }
        // Whatever comes next is the copy of it nearest to whoever walks: the woods lead over the seam.
        const [tw, td] = world.head.tile, copy = (q: Vector3) => { q.x += tw * Math.round((walker.position.x - q.x) / tw); q.z += td * Math.round((walker.position.z - q.z) / td); };
        route.forEach(copy); if (going) copy(going);
        const flat = (q: Vector3) => Math.hypot(q.x - walker.position.x, q.z - walker.position.z);
        while (route.length && flat(route[0]) < (route.length > 1 ? 0.4 : 0.22)) route.shift();
        // Round a corner one cuts it a little: the way leads to a place between this one and the next.
        const to = route[0] ?? null;
        going = to ? to.clone() : going;
        if (to && route[1]) going!.lerp(route[1], Math.max(0, 0.5 - flat(to) * 0.4));

        let [yaw, pitch] = aim(look[0][2], going);
        for (const [a, b, what] of look.slice(1)) {
          if (t < a) break;
          const k = ease((t - a) / Math.max(0.01, b - a)), [y, p] = aim(what, going);
          yaw += around(y - yaw) * k; pitch += (p - pitch) * k;
        }
        walker.yaw += around(yaw - walker.yaw); walker.pitch = pitch;
        const wish: Intent = { ahead: 0, right: 0, brisk: pace > 1.05 };
        if (to) {
          const dx = going!.x - walker.position.x, dz = going!.z - walker.position.z, d = Math.max(0.01, Math.hypot(dx, dz)), k = Math.min(1, wish.brisk ? pace / 2 : pace) / d, s = Math.sin(yaw), c = Math.cos(yaw);
          wish.ahead = (-s * dx - c * dz) * k; wish.right = (c * dx - s * dz) * k;
        }
        const aims = zoom.filter(([at]) => t >= at).at(-1);
        z.pace = aims?.[2] ?? 1;
        if (aims && Math.abs(aims[1] - z.at) > 0.006 + 0.02 * z.pace) z.hold(Math.sign(aims[1] - z.at));
        if (once(take.cut)) { walker.body.breath.startle(); power.cut(1, take.haste, scene.deeds.watched(walker.position)); }
        if (once(take.omen)) omen.pass(scene.view.eye.value, walker.yaw);
        if (once(take.horn)) say('horn');
        if (take.age !== undefined && i === -first) optics.age.value = take.age;

        walker.times = z.times;
        walker.body.breath.warm = scene.inside;
        walker.update(TICK, wish);
        // To see a route it is enough to draw what is kept and the one before it.
        if (every < 5 || (first + i + 1 + 600 * every) % every < 2) draw(clock + t, i, walker.velocity);

        const { position: p, velocity: v, body } = walker, up = Array.from(power.up, (x) => Math.round(x * 1000) / 1000), now = up.join();
        trace.moments.push({ x: p.x, y: p.y + 1.62, z: p.z, yaw: walker.yaw, pitch: walker.pitch, speed: Math.hypot(v.x, v.z), breaths: body.breaths, effort: body.effort, breathing: body.breathing, depth: body.depth(), air: { ...body.breath.now },
          gust: scene.gust, under: scene.under(p.x, p.z), cover: scene.cover(p), zoom: z.speed * z.pace, focus: optics.searching, inside: scene.inside, up: now === volts ? undefined : up, engine: scene.engine ? { ...scene.engine } : undefined } satisfies Moment);
        volts = now;
        const n = first + i;
        if (n < 0 || n % every) return;
        const index = kept++;
        sent.push(read(w, h).then((b) => fetch(`${into}/${index}`, { method: 'POST', mode: 'no-cors', body: b })));
        // The next frame waits while too many are under way.
        if (sent.length > FLYING) { const again = job, oldest = sent.at(-FLYING)!; job = null; void oldest.then(() => { if (!job) job = again; }); }
      }, every < 5 ? 1 : every);
      await Promise.all(sent);
      (globalThis as unknown as { trace: Trace }).trace = trace;
      return { frames: kept, steps: trace.events.filter((e) => e[1] === 'step').length, at: [walker.position.x, walker.position.z, walker.yaw, walker.pitch] };
    },

    /** The sound of the take filmed last, as a WAV in base64. */
    score: (music = false, seed = 5) => score((globalThis as unknown as { trace: Trace }).trace, heard(world), music, seed),

    /** One picture, drawn over and over with the grid moved by less than a pixel, and the mean of them sent off as raw 16-bit RGB. */
    async still(s: Still, w: number, h: number, into: string): Promise<void> {
      const { look = 'eyes', time = 30, passes = 16, fov = 40, zoom = 0 } = s, cam: PerspectiveCamera = scene.camera, z = scene.optics.zoom;
      lift = s.lift ?? 0;
      walker.look = scene.look = look; z.at = zoom; scene.optics.age.value = 99;
      const frame = (a: number, b: number) => { size(a, b); if (look === 'eyes') { cam.fov = fov; cam.updateProjectionMatrix(); scene.view.tele.value = (Math.tan((31 * Math.PI) / 180) / Math.tan((fov * Math.PI) / 360)) * (h / 945); } };
      // Lived through small, as nobody keeps those pictures.
      frame(Math.round(w / 4), Math.round(h / 4)); stand(s.at, s.to);
      if (s.stops) scene.view.exposure.value = 225 * 2 ** s.stops;
      let now = time - 4;
      const put = (dt: number, i: number) => { walker.place(walker.position.x, walker.position.z, walker.yaw, walker.pitch, walker.position.y); draw((now += dt), i, still); };
      if (s.cut !== undefined) scene.power.cut(1);
      if (s.omen !== undefined) scene.omen.pass(scene.view.eye.value, walker.yaw);
      // Lived through, so that whatever dissolves, burns or settles has done so.
      const lived = Math.round(Math.max(4, s.cut ?? 0, s.omen ?? 0) * 60);
      await frames(lived, (i) => put(TICK, i + 1));
      frame(w, h);
      await frames(3, (i) => put(TICK, lived + 1 + i));
      const sum = new Float32Array(w * h * 3), many = new Uint8Array(w * h), padded = Math.ceil((w * 4) / 256) * 256;
      for (let k = 0; k < passes; k++) {
        // By whole pixels too, and back again below: what dissolves does so by a pattern that lies still on the grid.
        const far = look === 'eyes' ? 1 : 0, ix = far * ((k * 5) % 8), iy = far * ((k * 3 + (k >> 3)) % 8), fx = ((k * 0.7548776662) % 1) - 0.5, fy = ((k * 0.5698402909) % 1) - 0.5;
        if (far) { cam.setViewOffset(w, h, ix + fx, iy + fy, w, h); scene.nudge.set((ix + fx) / w, (iy + fy) / h); }
        await frames(1, () => put(far ? 1e-7 : TICK, lived + 4 + k));
        // Rows may arrive padded to 256 bytes, or not.
        const b = new Uint8Array(await read(w, h)), row = b.length >= padded * (h - 1) + w * 4 ? padded : w * 4;
        for (let y = 0; y < h - iy; y++) for (let x = 0, a = y * row, o = (y + iy) * w + ix; x < w - ix; x++, a += 4, o++) { sum[o * 3] += b[a]; sum[o * 3 + 1] += b[a + 1]; sum[o * 3 + 2] += b[a + 2]; many[o]++; }
      }
      cam.clearViewOffset(); scene.nudge.set(0, 0);
      const out = new Uint16Array(w * h * 3);
      for (let i = 0; i < out.length; i++) out[i] = Math.round((sum[i] * 257) / many[(i / 3) | 0]);
      await fetch(`${into}/0`, { method: 'POST', mode: 'no-cors', body: out.buffer });
    },
  };
}
