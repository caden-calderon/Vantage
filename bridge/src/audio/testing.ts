import { PerspectiveCamera, type Vector3 } from 'three/webgpu';
import { seeded } from '../core/random';
import { type Step, Walker } from '../core/walker';
import { BAY, HALF_WIDTH, LAMP_X, LAMP_Y } from '../scenes/bridge/layout';
import { MOODS } from '../scenes/bridge/moods';
import type { Lean } from './lean';
import { Music } from './music';
import { AMBIENCE, MUSIC, Shelf } from './shelf';
import { Soundscape } from './soundscape';

/** What scripts/listen.mjs can play: where it starts, how long it lasts, and which keys go down (or up, with a minus) when. */
interface Scenario { at: [x: number, z: number, yaw: number, pitch: number]; seconds: number; keys?: [number, string][]; only?: 'near' | 'world' | 'music'; lean?: [number, Partial<Lean>][]; thunder?: [at: number, distance: number, bearing: number, power: number][]; bells?: [at: number, bearing: number, key: number][]; glide?: (t: number) => [number, number, number, number] }

/** How each mood is meant to lean the sound. */
const PLACES: Record<string, Partial<Lean>> = Object.fromEntries(MOODS.map((m) => [m.name, m.sound]));

const W = 'KeyW', RUN = 'ShiftLeft';
const stride: [number, string][] = [[0.6, W], [9.5, `-${W}`]];
export const SCENARIOS: Record<string, Scenario> = {
  walk: { at: [0, 40, 0, 0], seconds: 11, keys: stride },
  steps: { at: [0, 40, 0, 0], seconds: 11, keys: stride, only: 'near' },
  deep: { at: [2.6, 40, 0, 0], seconds: 11, keys: stride, only: 'near' },
  run: { at: [0, 40, 0, 0], seconds: 14, keys: [[0.6, W], [0.6, RUN], [10.5, `-${W}`], [10.5, `-${RUN}`]] },
  runsteps: { at: [0, 40, 0, 0], seconds: 11, keys: [[0.6, W], [0.6, RUN], [9.5, `-${W}`], [9.5, `-${RUN}`]], only: 'near' },
  middle: { at: [0, 40, 0, 0], seconds: 24 },
  lamp: { at: [2.9, 40, -Math.PI / 2, -0.7], seconds: 24 },
  hum: { at: [2.9, 40, -Math.PI / 2, -0.7], seconds: 8, only: 'world' },
  // Up to the railing, along five bays of it, then turning right round.
  along: { at: [0, 40, 0, 0], seconds: 24, only: 'world', glide: (t) => [Math.min(2.8, t * 0.7), 40 - Math.max(0, Math.min(t, 16) - 5) * 1.1, t < 17 ? 0 : (t - 17) * 0.9, 0] },
  music: { at: [0, 40, 0, 0], seconds: 60, keys: [[0, 'KeyM']] },
  tune: { at: [0, 40, 0, 0], seconds: 120, only: 'music', keys: [[0, 'KeyM']] },
  breath: { at: [0, 40, 0, 0], seconds: 30, only: 'near' },
  still: { at: [0, 40, 0, 0], seconds: 30, only: 'world' },
  // Run for a while, then stand and get the breath back.
  spent: { at: [0, 40, 0, 0], seconds: 40, only: 'near', keys: [[0.3, W], [0.3, RUN], [18, `-${W}`], [18, `-${RUN}`]] },
  // Over the hush, as it is heard: near, middling and far.
  thunder: { at: [0, 40, 0, 0], seconds: 100, only: 'world', thunder: [[4, 800, 0.8, 1], [36, 2500, -1.2, 1], [68, 5000, 2.5, 1]] },
  // Each alone over the hush, then over a walk, to be judged against the steps; and over a walk with music.
  ...Object.fromEntries([80, 300, 1000, 3500].flatMap((d) => [
    [`strike-${d}`, { at: [0, 40, 0, 0], seconds: 22, only: 'world', thunder: [[1, d, 0.8, 1]] }],
    [`walkstrike-${d}`, { at: [0, 40, 0, 0], seconds: 22, keys: [[0.4, W]], thunder: [[4, d, 0.8, 1]] }],
  ] as [string, Scenario][])),
  bell: { at: [0, 40, 0, 0], seconds: 30, only: 'world', bells: [[2, 1.2, 0]] },
  // The strongest there is, over running, with music.
  storm: { at: [0, 40, 0, 0], seconds: 30, keys: [[0, 'KeyM'], [0.5, W], [0.5, RUN]], thunder: [[3, 60, 0.8, 1.5], [6, 60, -0.5, 1.5]] },
  ...Object.fromEntries(Object.entries(PLACES).flatMap(([name, lean]) => [
    [`air-${name}`, { at: [0, 40, 0, 0], seconds: 24, only: 'world', lean: [[0, lean]] }],
    [`hum-${name}`, { at: [2.9, 40, -Math.PI / 2, -0.7], seconds: 10, only: 'world', lean: [[0, { ...lean, wind: 0, snowfall: 0 }]] }],
    [`tune-${name}`, { at: [0, 40, 0, 0], seconds: 110, only: 'music', keys: [[0, 'KeyM']], lean: [[0, lean]] }],
  ])),
  // From one hill to the next and the next, faster than anyone walks.
  hills: { at: [0, 40, 0, 0], seconds: 150, only: 'music', keys: [[0, 'KeyM']], lean: [[0, {}], [40, PLACES.teal], [95, PLACES.red]] },
  evening: { at: [0, 40, 0, 0], seconds: 150, keys: [[0, 'KeyM'], [20, W], [50, `-${W}`], [90, W], [120, `-${W}`], [138, 'KeyM']] },
};

/** Plays a scenario through the real graph and the real walker, as fast as the machine can, into a 16-bit WAV. */
export async function listen(name: string, seed = 5, fps = 60): Promise<{ wav: string; share: number; steps: number[] }> {
  const s = SCENARIOS[name], rate = 48000, ctx = new OfflineAudioContext(2, s.seconds * rate, rate), shelf = new Shelf(), random = seeded(seed);
  await Promise.all([shelf.decode(ctx, [...AMBIENCE, ...MUSIC]), Music.prepare(ctx)]);
  const scape = new Soundscape(ctx, shelf, { bay: BAY, x: LAMP_X, height: LAMP_Y }, random);
  for (const bus of ['near', 'world'] as const) if (s.only && s.only !== bus) scape[bus].disconnect();
  // Another tab opening would take the focus, and the walker lets go of its keys when that happens.
  window.addEventListener('blur', (e) => e.stopImmediatePropagation(), true);
  const walker = new Walker(new PerspectiveCamera(), { height: () => 0, confine: (p: Vector3) => { p.x = Math.max(-HALF_WIDTH + 0.35, Math.min(HALF_WIDTH - 0.35, p.x)); } }, document.createElement('div'));
  walker.place(...s.at);
  const who = { x: s.at[0], y: 1.62, z: s.at[1], yaw: s.at[2], pitch: s.at[3], speed: 0, breaths: 0, effort: 0, breathing: 0.2, depth: 0 }, steps: number[] = [];
  walker.onStep = (step: Step) => { steps.push(ctx.currentTime); scape.step(step, who); };
  const keys = [...(s.keys ?? [])], leans = [...(s.lean ?? [])], claps = [...(s.thunder ?? [])], bells = [...(s.bells ?? [])];
  let busy = 0, music = false;
  const frame = (t: number) => {
    while (keys.length && keys[0][0] <= t) {
      const [, code] = keys.shift()!;
      if (code === 'KeyM') scape.play((music = !music)); else document.dispatchEvent(new KeyboardEvent(code[0] === '-' ? 'keyup' : 'keydown', { code: code.replace('-', '') }));
    }
    while (leans.length && leans[0][0] <= t) scape.lean(leans.shift()![1]);
    while (claps.length && claps[0][0] <= t) { const [, distance, bearing, power] = claps.shift()!; scape.thunder(distance, bearing, power); }
    while (bells.length && bells[0][0] <= t) { const [, bearing, key] = bells.shift()!; scape.toll(bearing, key, who); }
    walker.update(1 / fps);
    if (s.glide) walker.place(...s.glide(t));
    Object.assign(who, { x: walker.position.x, z: walker.position.z, yaw: walker.yaw, pitch: walker.pitch, speed: Math.hypot(walker.velocity.x, walker.velocity.z), breaths: walker.body.breaths, effort: walker.body.effort, breathing: walker.body.breathing, depth: walker.body.depth() });
    // The scene's own gusts, as in BridgeScene.render.
    const time = 20 + t;
    scape.update(who, 1 + 0.9 * 0.37 * Math.cos(time * 0.37) + 0.4 * 0.91 * Math.cos(time * 0.91 + 1));
  };
  frame(0);
  for (let i = 1; i < s.seconds * fps; i++) void ctx.suspend(i / fps).then(() => { const t0 = performance.now(); frame(i / fps); busy += performance.now() - t0; return ctx.resume(); });
  const t0 = performance.now(), sound = await ctx.startRendering(), spent = performance.now() - t0;
  walker.dispose();
  const l = sound.getChannelData(0), r = sound.getChannelData(1), pcm = new Int16Array(l.length * 2);
  for (let i = 0; i < l.length; i++) { pcm[i * 2] = Math.max(-1, Math.min(1, l[i])) * 32767; pcm[i * 2 + 1] = Math.max(-1, Math.min(1, r[i])) * 32767; }
  const head = new DataView(new ArrayBuffer(44)), text = (at: number, v: string) => { for (let i = 0; i < v.length; i++) head.setUint8(at + i, v.charCodeAt(i)); };
  text(0, 'RIFF'); head.setUint32(4, 36 + pcm.byteLength, true); text(8, 'WAVEfmt '); head.setUint32(16, 16, true); head.setUint16(20, 1, true); head.setUint16(22, 2, true);
  head.setUint32(24, rate, true); head.setUint32(28, rate * 4, true); head.setUint16(32, 4, true); head.setUint16(34, 16, true); text(36, 'data'); head.setUint32(40, pcm.byteLength, true);
  const url = await new Promise<string>((done) => { const f = new FileReader(); f.onload = () => done(f.result as string); f.readAsDataURL(new Blob([head.buffer as ArrayBuffer, pcm])); });
  console.info(`${name}: script ${(busy / s.seconds / 10).toFixed(2)} %`);
  return { wav: url.slice(url.indexOf(',') + 1), share: spent / 10 / s.seconds, steps };
}
