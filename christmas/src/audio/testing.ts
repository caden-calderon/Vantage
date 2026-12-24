import { PerspectiveCamera } from 'three/webgpu';
import { seeded } from '../core/random';
import { type Step, Walker } from '../core/walker';
import { Sound } from './index';
import { Mains } from './mains';
import { Music } from './music';
import type { World } from './neighborhood';
import type { Source } from './place';
import { AMBIENCE, MUSIC, Shelf, smooth } from './shelf';
import { Soundscape } from './soundscape';
import type { Underfoot } from './steps';

type Spot = [x: number, z: number, yaw: number, pitch: number];
/** What scripts/listen.mjs can play: where it starts, how long it lasts, and which keys go down (or up, with a minus) when. */
interface Scenario { at: Spot; seconds: number; keys?: [number, string][]; only?: 'near' | 'world' | 'things' | 'music'; under?: Underfoot; cover?: number | ((t: number) => number);
  /** Moves without walking, for what is heard along a way. */
  glide?: (t: number) => Spot;
  /** When the power goes. It comes back as it does on the page. */
  cut?: number; bells?: [at: number, from: number, seconds: number]; horn?: number;
  /** Only these kinds of sources. */
  kinds?: string[] }

const ROAD: Underfoot = { deep: 0, packed: 1, ice: 0 }, POWDER: Underfoot = { deep: 1, packed: 0, ice: 0 }, ICE: Underfoot = { deep: 0, packed: 0, ice: 1 };
const W = 'KeyW', stride: [number, string][] = [[0.6, W], [9.5, `-${W}`]];
const HOUSES = 13, PARK = 14;

interface Plan { tile: [number, number]; lots: { x: number; z: number; yaw: number; y: number }[]; things: { asset: string; x: number; z: number; y: number }[] }
/** The neighborhood as planned, with a television, a furnace and so on where a house might have them. */
function neighborhood(plan: Plan): World {
  const sources: Source[] = [];
  plan.lots.forEach((l, i) => {
    // `right` and `back` of the middle of the front, which looks towards (sin yaw, cos yaw).
    const put = (kind: Source['kind'], right: number, back: number, up: number) => sources.push({ kind, x: l.x + right * Math.cos(l.yaw) - back * Math.sin(l.yaw), y: l.y + up, z: l.z - right * Math.sin(l.yaw) - back * Math.cos(l.yaw), circuit: i + 1 });
    if (i % 3 !== 2) put('tv', 3, 3, 1.3);
    if (i % 4 === 2) put('music', 2.5, 2.5, 1.4);
    put('furnace', 7, 5, 0.6);
    if (i % 3 === 1) put('clock', -3, 1.6, 2);
  });
  let lamp = PARK;
  for (const t of plan.things) {
    if (t.asset === 'streetlamp') sources.push({ kind: 'hum', x: t.x, y: t.y + 7.6, z: t.z, circuit: ++lamp });
    if (t.asset === 'swings') sources.push({ kind: 'creak', x: t.x, y: t.y + 2.3, z: t.z, circuit: 0 });
    if (t.asset === 'train') sources.push({ kind: 'train', x: t.x, y: t.y + 0.2, z: t.z, circuit: PARK });
    if (t.asset === 'payphone') sources.push({ kind: 'payphone', x: t.x, y: t.y + 1.9, z: t.z, circuit: PARK });
  }
  return { tile: plan.tile, sources };
}

/** Seconds after the cut at which each circuit is back, much as world/power.ts has it. */
function returns(random: () => number): number[] {
  const order = Array.from({ length: HOUSES }, (_, i) => i + 1).sort(() => random() - 0.5), back = new Array<number>(24).fill(21);
  let t = 21;
  order.forEach((c, i) => { back[c] = t; t += i ? 0.5 + 2.6 * random() * random() : 6.5; });
  back[PARK] = t - 1.5;
  for (let c = PARK + 1; c < 24; c++) back[c] = back[order[5]] + 16;
  return back;
}
const up = (c: number, since: number, back: number[]): number => {
  if (since < 0) return 1;
  if (since < 0.28) return 1 - since / 0.28;
  const s = since - back[c];
  if (s < 0) return 0;
  return c > PARK ? (s < 2 ? 0.012 * (Math.sin(s * 31) > -0.3 ? 1 : 0.2) : 0.03 + 0.97 * smooth(2.7, 55, s)) : s < 0.1 ? s * 5.6 : s < 1.2 ? 0.6 : 0.95;
};

/** So far in front of the ith house, `side` metres to its right, looking at it. */
const before = ({ lots }: Plan, i: number, side: number, off: number): Spot => { const l = lots[i]; return [l.x + side * Math.cos(l.yaw) + off * Math.sin(l.yaw), l.z - side * Math.sin(l.yaw) + off * Math.cos(l.yaw), l.yaw, 0]; };
const there = (t: number, a: number, b: number, c: number, d: number) => smooth(a, b, t) * (1 - smooth(c, d, t));

/** Every one of them, on a given plan. */
export function scenarios(plan: Plan): Record<string, Scenario> {
  const door = (house: number, side: number, far: number, close: number, seconds: number, more: Partial<Scenario> = {}): Scenario => ({
    at: before(plan, house, side, far), seconds, glide: (t) => before(plan, house, side, far + (close - far) * there(t, 1, seconds * 0.4, seconds * 0.68, seconds - 1)), ...more });
  const swing = plan.things.find((t) => t.asset === 'swings')!, tree = plan.things.find((t) => t.asset === 'train')!, phone = plan.things.find((t) => t.asset === 'payphone')!, lamp = plan.things.find((t) => t.asset === 'streetlamp')!;
  const street: Spot = [-20, 41, -Math.PI / 2, 0];
  return {
    // As it comes.
    street: { at: street, seconds: 24, keys: [[1, W], [16, `-${W}`]] },
    window: door(0, 3, 14, 0.9, 34),
    song: door(2, 2.5, 22, 0.9, 40),
    // From deep in the woods, behind the third house, out to its back wall.
    woods: { at: before(plan, 2, 0, -60), seconds: 60, cover: (t) => 1 - smooth(20, 52, t), glide: (t) => { const [x, z, yaw] = before(plan, 2, 0, -58 + Math.max(0, t - 4) * 0.85); return [x, z, yaw + Math.PI, 0]; } },
    woodsong: { at: before(plan, 2, 0, -60), seconds: 60, only: 'things', kinds: ['music', 'hum'], cover: (t) => 1 - smooth(20, 52, t), glide: (t) => { const [x, z, yaw] = before(plan, 2, 0, -58 + Math.max(0, t - 4) * 0.85); return [x, z, yaw + Math.PI, 0]; } },
    woodswalk: { at: [-20, 100, 0, 0], seconds: 24, cover: 0.9, under: POWDER, keys: [[2, W], [18, `-${W}`]] },
    cut: { at: street, seconds: 70, cut: 8 },
    windowcut: { at: before(plan, 0, 3, 1.2), seconds: 62, cut: 8 },
    bells: { at: street, seconds: 30, bells: [4, 0.6, 20] },
    tree: { at: [tree.x, tree.z + 9, 0, 0], seconds: 80, keys: [[0, 'KeyM']] },
    // One thing at a time.
    still: { at: street, seconds: 24, only: 'world' },
    hush: { at: street, seconds: 24, only: 'world', kinds: [] },
    trees: { at: [-20, 100, 0, 0], seconds: 40, only: 'world', cover: 1, kinds: [] },
    road: { at: street, seconds: 11, keys: stride, only: 'near' },
    powder: { at: street, seconds: 11, keys: stride, only: 'near', under: POWDER },
    ice: { at: street, seconds: 11, keys: stride, only: 'near', under: ICE },
    powderrun: { at: street, seconds: 11, keys: [[0.5, 'ShiftLeft'], ...stride], only: 'near', under: POWDER },
    tv: { at: before(plan, 0, 3, 1), seconds: 40, only: 'things', kinds: ['tv'] },
    tvroad: { at: before(plan, 0, 3, 11), seconds: 20, only: 'things', kinds: ['tv'] },
    tvcut: { at: before(plan, 0, 3, 1), seconds: 45, only: 'things', kinds: ['tv', 'clock', 'furnace', 'hum'], cut: 5 },
    radio: { at: before(plan, 2, 2.5, 1), seconds: 30, only: 'things', kinds: ['music'] },
    clock: { at: before(plan, 1, -3, 0.8), seconds: 10, only: 'things', kinds: ['clock'] },
    vent: door(0, 8.5, 20, 0, 24, { only: 'things', kinds: ['furnace'] }),
    lamp: { at: [lamp.x + 1, lamp.z + 1, 0, 0], seconds: 14, only: 'things', kinds: ['hum'] },
    swing: { at: [swing.x, swing.z + 4, 0, 0], seconds: 24, only: 'things', kinds: ['creak'] },
    train: { at: [tree.x, tree.z + 4, 0, 0], seconds: 24, only: 'things', kinds: ['train'] },
    phone: { at: [phone.x, phone.z + 1.2, 0, 0], seconds: 30, only: 'things', kinds: ['payphone'], cut: 6 },
    bellsolo: { at: street, seconds: 26, only: 'things', kinds: [], bells: [2, 0.6, 20] },
    horn: { at: street, seconds: 24, only: 'things', kinds: [], horn: 2 },
    town: { at: street, seconds: 12, only: 'things', kinds: ['furnace', 'hum'] },
    // The music by itself, for each place it leans to.
    'tune-street': { at: street, seconds: 150, only: 'music', keys: [[0, 'KeyM']] },
    'tune-tree': { at: [tree.x, tree.z + 7, 0, 0], seconds: 150, only: 'music', keys: [[0, 'KeyM']] },
    'tune-woods': { at: [-20, 100, 0, 0], seconds: 100, only: 'music', cover: 1, keys: [[0, 'KeyM']] },
    'tune-cut': { at: [tree.x, tree.z + 7, 0, 0], seconds: 80, only: 'music', cut: 20, keys: [[0, 'KeyM']] },
    // Everything that can come together, at the loudest place: by the window, walking on the spot, with music.
    all: { at: before(plan, 0, 3, 1.2), seconds: 40, keys: [[0, 'KeyM'], [1, W], [1, 'ShiftLeft']], cut: 12, bells: [16, 0, 12], horn: 14 },
  };
}

/** The page's own Sound on a real, muted clock: woken by a click, walked past everything, cut off and brought back. Says what went wrong, or how it stood at the end. */
export async function live(): Promise<string> {
  const plan = await read(), place = neighborhood(plan), wrong: string[] = [], element = document.createElement('div');
  const complain = console.error;
  console.error = (...a: unknown[]) => { wrong.push(a.map((x) => (x instanceof Error ? x.stack ?? x.message : String(x))).join(' ')); };
  window.addEventListener('error', (e) => wrong.push(e.message)); window.addEventListener('unhandledrejection', (e) => wrong.push(String(e.reason)));
  const sound = new Sound(element, place), walker = new Walker(new PerspectiveCamera(), { height: () => 0, confine: () => undefined }, document.createElement('div'));
  walker.onStep = (s) => sound.step(s, ROAD);
  const lots = plan.lots, begun = performance.now(), key = () => document.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyM' })), done = new Set<string>();
  const once = (name: string, at: number, t: number, what: () => void) => { if (t >= at && !done.has(name)) { done.add(name); what(); } };
  // Cut before anything has been woken, as may happen; then again in earnest.
  sound.cut();
  element.click();
  let volts = 0;
  for (let t = 0; t < 14; t = (performance.now() - begun) / 1000) {
    once('up', 1.5, t, () => { volts = 1; for (let c = 1; c <= PARK; c++) sound.back(c); });
    once('music', 2, t, key);
    once('cut', 6, t, () => { sound.cut(); sound.cut(); volts = 0; });
    once('back', 7.5, t, () => { volts = 1; for (let c = 1; c <= PARK; c++) { sound.back(c); sound.back(c); } });
    once('bells', 8, t, () => sound.bells({ x: 10, z: -300 }, 5));
    once('off', 11, t, key); once('on', 11.5, t, key);
    // From house to house, faster than anyone walks.
    const l = lots[Math.floor(t) % lots.length], off = 14 - 13 * (t % 1);
    walker.place(l.x + off * Math.sin(l.yaw), l.z + off * Math.cos(l.yaw), l.yaw, 0);
    walker.update(1 / 60, true);
    sound.update(walker, 1, ROAD, t > 9 ? 0.5 : 0, () => volts);
    await new Promise((r) => setTimeout(r, 16));
  }
  const inside = sound as unknown as { ctx: AudioContext; scape: unknown }, state = `${inside.ctx.state}, clock at ${inside.ctx.currentTime.toFixed(1)} s, ${inside.scape ? 'playing' : 'NOTHING PLAYING'}`;
  sound.dispose(); walker.dispose();
  await new Promise((r) => setTimeout(r, 200));
  console.error = complain;
  return `${state}; ${wrong.length ? `WRONG: ${wrong.join(' | ')}` : 'no errors'}`;
}

export const names = async (): Promise<string[]> => Object.keys(scenarios(await read()));
const read = async (): Promise<Plan> => (await fetch('/plan/plan.json')).json() as Promise<Plan>;

/** Plays a scenario through the real graph and the real walker, as fast as the machine can, into a 16-bit WAV. */
export async function listen(name: string, seed = 5, fps = 60): Promise<{ wav: string; share: number; steps: number[]; bad: number }> {
  const plan = await read(), s = scenarios(plan)[name];
  if (!s) throw new Error('no such scenario');
  const rate = 48000, ctx = new OfflineAudioContext(2, s.seconds * rate, rate), shelf = new Shelf(), random = seeded(seed), place = neighborhood(plan);
  if (s.kinds) place.sources = place.sources.filter((x) => s.kinds!.includes(x.kind));
  await Promise.all([shelf.decode(ctx, [...AMBIENCE, ...MUSIC]), Music.prepare(ctx)]);
  const mains = new Mains([...new Set(place.sources.map((x) => x.circuit))]), scape = new Soundscape(ctx, shelf, place, mains, random);
  for (const bus of ['near', 'world'] as const) if (s.only && s.only !== bus && !(s.only === 'things' && bus === 'world')) scape[bus].disconnect();
  if (s.only === 'things') scape.snow.disconnect();
  // Another tab opening would take the focus, and the walker lets go of its keys when that happens.
  window.addEventListener('blur', (e) => e.stopImmediatePropagation(), true);
  const walker = new Walker(new PerspectiveCamera(), { height: () => 0, confine: () => undefined }, document.createElement('div')), under = s.under ?? ROAD;
  walker.place(...s.at);
  const who = { x: s.at[0], y: 1.62, z: s.at[1], yaw: s.at[2], pitch: s.at[3], speed: 0, breaths: 0, effort: 0, breathing: 0.2, depth: 0 }, steps: number[] = [];
  walker.onStep = (step: Step) => { steps.push(ctx.currentTime); scape.step(step, under, who); };
  const keys = [...(s.keys ?? [])], back = returns(seeded(seed + 1)), told = new Set<number>();
  let busy = 0, music = false, gone = false, rang = false, blown = false;
  const frame = (t: number) => {
    while (keys.length && keys[0][0] <= t) {
      const [, code] = keys.shift()!;
      if (code === 'KeyM') scape.play((music = !music)); else document.dispatchEvent(new KeyboardEvent(code[0] === '-' ? 'keyup' : 'keydown', { code: code.replace('-', '') }));
    }
    const since = s.cut === undefined ? -1 : t - s.cut;
    if (since >= 0 && !gone) { gone = true; mains.cut(); scape.cut(who); }
    if (gone) for (let c = 1; c <= PARK; c++) if (since > back[c] && !told.has(c)) { told.add(c); if (mains.back(c)) scape.back(c, who); }
    if (s.bells && t >= s.bells[0] && !rang) { rang = true; scape.bells(s.bells[1], s.bells[2], who); }
    if (s.horn !== undefined && t >= s.horn && !blown) { blown = true; scape.horns(who); }
    walker.update(1 / fps);
    if (s.glide) walker.place(...s.glide(t));
    Object.assign(who, { x: walker.position.x, z: walker.position.z, yaw: walker.yaw, pitch: walker.pitch, speed: Math.hypot(walker.velocity.x, walker.velocity.z), breaths: walker.body.breaths, effort: walker.body.effort, breathing: walker.body.breathing, depth: walker.body.depth() });
    const time = 20 + t, cover = typeof s.cover === 'function' ? s.cover(t) : s.cover ?? 0;
    scape.update(who, { gust: 1 + 0.9 * 0.37 * Math.cos(time * 0.37) + 0.4 * 0.91 * Math.cos(time * 0.91 + 1), underfoot: under, cover, volts: (c) => up(c, since, back) });
  };
  frame(0);
  for (let i = 1; i < s.seconds * fps; i++) void ctx.suspend(i / fps).then(() => { const t0 = performance.now(); try { frame(i / fps); } catch (e) { console.error(e); } busy += performance.now() - t0; return ctx.resume(); });
  const t0 = performance.now(), sound = await ctx.startRendering(), spent = performance.now() - t0;
  walker.dispose();
  const l = sound.getChannelData(0), r = sound.getChannelData(1), pcm = new Int16Array(l.length * 2);
  let bad = 0;
  for (let i = 0; i < l.length; i++) {
    if (!(Math.abs(l[i]) < 1 && Math.abs(r[i]) < 1)) bad++;
    pcm[i * 2] = Math.max(-1, Math.min(1, l[i])) * 32767; pcm[i * 2 + 1] = Math.max(-1, Math.min(1, r[i])) * 32767;
  }
  const head = new DataView(new ArrayBuffer(44)), text = (at: number, v: string) => { for (let i = 0; i < v.length; i++) head.setUint8(at + i, v.charCodeAt(i)); };
  text(0, 'RIFF'); head.setUint32(4, 36 + pcm.byteLength, true); text(8, 'WAVEfmt '); head.setUint32(16, 16, true); head.setUint16(20, 1, true); head.setUint16(22, 2, true);
  head.setUint32(24, rate, true); head.setUint32(28, rate * 4, true); head.setUint16(32, 4, true); head.setUint16(34, 16, true); text(36, 'data'); head.setUint32(40, pcm.byteLength, true);
  const url = await new Promise<string>((done) => { const f = new FileReader(); f.onload = () => done(f.result as string); f.readAsDataURL(new Blob([head.buffer as ArrayBuffer, pcm])); });
  console.info(`${name}: script ${(busy / s.seconds / 10).toFixed(2)} %`);
  return { wav: url.slice(url.indexOf(',') + 1), share: spent / 10 / s.seconds, steps, bad };
}
