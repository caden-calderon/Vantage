import { PerspectiveCamera } from 'three/webgpu';
import { Gait } from '../core/gait';
import { seeded } from '../core/random';
import { type Step, Walker } from '../core/walker';
import { heard } from './heard';
import { Sound } from './index';
import { Mains } from './mains';
import { Music } from './music';
import type { World } from './neighborhood';
import { type Source, round } from './place';
import { type Ground, known } from './floors';
import { HOUSES as OPEN, Rooms } from './open';
import { AMBIENCE, LATER, MUSIC, RARE, Shelf, smooth } from './shelf';
import { HAPPENS } from './things';
import { type Listener, Soundscape } from './soundscape';
import type { Underfoot } from './steps';
import type { Lot } from './stories';
import { openCrate } from '../world/crate';

type Spot = [x: number, z: number, yaw: number, pitch: number];
/** What scripts/listen.mjs can play: where it starts, how long it lasts, and which keys go down (or up, with a minus) when. */
interface Scenario { at: Spot; seconds: number; keys?: [number, string][]; only?: 'near' | 'world' | 'things' | 'music'; under?: Underfoot; cover?: number | ((t: number) => number);
  /** What has been done in a house, and when; when the camcorder's lamp goes on and off; and whether the signalman's train runs. */
  deeds?: [at: number, house: string, name: string][]; lamp?: [on: number, off: number]; rolls?: 'track' | 'garden'; leaps?: number[];
  /** Decibels on every step indoors, to compare. */
  boots?: number;
  /** Another sound for one of those that answer to a deed (HAPPENS), to compare: which deed, what it says, and what instead. */
  instead?: [key: string, what: string, by: string];
  /** Moves without walking, for what is heard along a way. */
  glide?: (t: number) => Spot;
  /** When the power goes. It comes back as it does on the page. */
  cut?: number; bells?: [at: number, from: number, seconds: number]; horn?: number;
  /** What passes over as world/omen.ts sends it: when, and from which side of where one looks. */
  over?: [at: number, side: -1 | 1];
  /** One house without its light, from when to when. */
  off?: [house: string, from: number, to: number];
  /** Somebody rings in the dark, and the houses wait for it as they do on the page. */
  rings?: boolean;
  /** When midnight strikes. */
  twelve?: number;
  /** Only these kinds of sources. */
  kinds?: string[];
  /** The sources as the page has them, and every house with its story. */
  real?: boolean;
  /** When the camcorder is taken up, and put down again. How fast the lens moves, when it strikes an end, how hard it searches. */
  hold?: [up: number, down?: number]; zoom?: (t: number) => number; ends?: [at: number, which: -1 | 1][]; focus?: (t: number) => number;
  /** A way on foot in a house's own axes, each point with the seconds one stands there. Who goes through the front door is inside. */
  way?: { house: string; points: Point[] };
  /** Turned from the nearest thing of a kind by so many degrees, wherever one stands: 0 looks at it, 90 has it on the right, 180 behind; and by how many degrees one goes on turning in a second. */
  facing?: [kind: string, degrees: number, asecond?: number] }
/** A place in a house, the seconds one stands there, and how high over its ground floor that is. */
type Point = [right: number, back: number, stay: number, up?: number];

const ROAD: Underfoot = { deep: 0, packed: 1, ice: 0 }, POWDER: Underfoot = { deep: 1, packed: 0, ice: 0 }, ICE: Underfoot = { deep: 0, packed: 0, ice: 1 };
const W = 'KeyW', stride: [number, string][] = [[0.6, W], [9.5, `-${W}`]];
const HOUSES = 13, PARK = 14;

interface Plan { tile: [number, number]; lots: Lot[]; things: { asset: string; x: number; z: number; y: number }[] }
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

/** Where it comes from, for whoever stands there: Omen.pass and Omen.spot, half a bow back from where it is nearest. */
const comes = (x: number, z: number, yaw: number, side: number): { x: number; z: number } => {
  const a = yaw + side * 1.55, u = -(21 * 24) / 2 / 420, on = 420 * Math.sin(u), off = 420 * (1 - Math.cos(u)) * -side, dx = -Math.sin(a), dz = -Math.cos(a);
  return { x: x - Math.sin(yaw) * 78 + dx * on - dz * off, z: z - Math.cos(yaw) * 78 + dz * on + dx * off };
};

/** So far in front of the ith house, `side` metres to its right, looking at it. */
const before = ({ lots }: Plan, i: number, side: number, off: number): Spot => { const l = lots[i]; return [l.x + side * Math.cos(l.yaw) + off * Math.sin(l.yaw), l.z - side * Math.sin(l.yaw) + off * Math.cos(l.yaw), l.yaw, 0]; };
const there = (t: number, a: number, b: number, c: number, d: number) => smooth(a, b, t) * (1 - smooth(c, d, t));

/** Metres from one foot to the next on the flat; and on stairs, where every tread gets one, how deep a tread is and how fast one climbs. */
const STRIDE = 0.62, TREAD = 0.235, CLIMB = 0.46;

/** Where one is on such a way, and which way one looks; `gone` is counted in steps. */
function along(lot: Lot, points: Point[], pace = 0.95): (t: number) => { spot: Spot; right: number; back: number; high: number; speed: number; gone: number } {
  return (t) => {
    let gone = 0;
    for (let i = 0; ; i++) {
      const [r, b, stay, up = 0] = points[i], next = points[i + 1], at = (right: number, back: number, turn: number, speed: number, k = 0) => ({ right, back, high: up + ((next?.[3] ?? 0) - up) * k, speed, gone,
        spot: [lot.x + right * Math.cos(lot.yaw) - back * Math.sin(lot.yaw), lot.z - right * Math.sin(lot.yaw) - back * Math.cos(lot.yaw), lot.yaw - turn, 0] as Spot });
      const turn = next ? Math.atan2(next[0] - r, next[1] - b) : 0;
      if (t < stay || !next) return at(r, b, turn, 0);
      t -= stay;
      const far = Math.hypot(next[0] - r, next[1] - b), climbs = (next[3] ?? 0) !== up, v = climbs ? CLIMB : pace, took = far / v, steps = far / (climbs ? TREAD : STRIDE);
      if (t < took) { const k = t / took; gone += steps * k; return at(r + (next[0] - r) * k, b + (next[1] - b) * k, turn, v, k); }
      t -= took; gone += steps;
    }
  };
}

/** Where each voice is judged from, and what has to have happened. */
const VOICES: Record<string, { kind: Source['kind']; house: string; seconds: number; deeds?: Scenario['deeds']; points: Point[] }> = {
  answering: { kind: 'answering', house: 'blue', seconds: 32, deeds: [[0.5, 'blue', 'call']], points: [[2.4, 5.9, 90], [2.4, 6, 0]] },
  night: { kind: 'nightradio', house: 'couple', seconds: 45, points: [[3.8, 5.5, 90], [3.8, 5.6, 0]] },
  tape: { kind: 'tape', house: 'dark', seconds: 34, points: [[0, 1.8, 2], [2, 1.1, 90], [2.1, 1.1, 0]] },
  bench: { kind: 'benchradio', house: 'engineer', seconds: 24, points: [[0.4, 2.4, 1], [-1.4, 2.4, 90], [-1.5, 2.4, 0]] },
  line: { kind: 'line', house: 'grandmother', seconds: 22, points: [[2.86, 1.75, 1], [2.4, 3.3, 90], [2.4, 3.4, 0]] },
  baby: { kind: 'babyphone', house: 'ladder', seconds: 12, points: [[-0.7, 4, 90], [-0.7, 4.1, 0]] },
};

/** The lens as the wheel moves it (world/zoom.ts): run up in a few hundredths of a second, run down as fast. */
const run = (t: number, from: number, to: number) => (t < from ? 0 : t < to ? 1 - Math.exp(-(t - from) * 14) : Math.max(0, Math.exp(-(t - to) * 14) - 0.01));

/** Every one of them, on a given plan. */
export function scenarios(plan: Plan): Record<string, Scenario> {
  const door = (house: number, side: number, far: number, close: number, seconds: number, more: Partial<Scenario> = {}): Scenario => ({
    at: before(plan, house, side, far), seconds, glide: (t) => before(plan, house, side, far + (close - far) * there(t, 1, seconds * 0.4, seconds * 0.68, seconds - 1)), ...more });
  const swing = plan.things.find((t) => t.asset === 'swings')!, tree = plan.things.find((t) => t.asset === 'train')!, phone = plan.things.find((t) => t.asset === 'payphone')!, lamp = plan.things.find((t) => t.asset === 'streetlamp')!;
  const street: Spot = [-20, 41, -Math.PI / 2, 0], house = (name: string) => plan.lots.findIndex((l) => l.name === name);
  const story = (name: string, side: number, kind: string, seconds = 24): Scenario => ({ ...door(house(name), side, 14, 1, seconds), real: true, only: 'things', kinds: [kind] });
  // Out, back, a touch, a long run to the end, and back to the other one.
  const zooming = (t: number) => run(t, 2, 3.2) - run(t, 4, 5) + run(t, 6, 6.25) + run(t, 7.2, 7.45) + (t < 11 ? run(t, 8.5, 12) : 0) - (t < 16 ? run(t, 12.5, 17) : 0);
  const tour: Scenario['way'] = { house: 'ladder', points: [[0, -5, 1], [0, 0.6, 0], [-0.1, 1.8, 14], [-2.6, 2.3, 6], [-0.2, 3.6, 0], [0.2, 5.4, 12], [-0.2, 3.6, 0], [-4, 3.8, 0], [-6.8, 3.8, 0], [-7, 5.6, 8], [-6.8, 3.8, 0], [-4, 3.8, 0], [0, 1.8, 2], [0, 0.6, 0], [0, -5, 3]] };
  // Hers: in at the door, the living room by the window and by the fire, through the arch round the table, the kitchen, the back hall, bath and bedroom, and out by the stairs.
  const visit: Scenario['way'] = { house: 'grandmother', points: [[0, -5, 1], [0, 0.6, 0], [-0.1, 1.1, 2], [1.8, 1.1, 0], [2.75, 1.9, 14], [3.5, 3.6, 12], [3, 4.5, 0], [2.4, 5.6, 5], [0.2, 5.7, 0], [-1, 6, 24], [-0.4, 4.9, 0], [-0.4, 4.35, 0], [-2.6, 4.35, 0], [-3.7, 5.2, 7], [-2.6, 4.35, 0], [-2.5, 3.4, 0], [-3.1, 1.6, 8], [-2.5, 3.4, 0], [-2.4, 4.35, 0], [-0.4, 4.3, 0], [-0.4, 1.3, 1], [0, 0.6, 0], [0, -5, 3]] };
  // Up her stairs, a while in either room under the roof, and down again.
  const upstairs: Scenario['way'] = { house: 'grandmother', points: [[-0.1, 0.9, 4], [0.5, 1.2, 0], [0.5, 1.45, 0], [0.5, 4.27, 1, 2.7], [0.5, 4.7, 4, 2.7], [-0.6, 4.7, 0, 2.7], [-2.2, 3.6, 16, 2.7], [-0.6, 4.7, 0, 2.7], [1.5, 4.7, 0, 2.7], [2.75, 3, 14, 2.7], [1.5, 4.7, 0, 2.7], [0.5, 4.7, 0, 2.7], [0.5, 4.27, 0, 2.7], [0.5, 1.45, 0], [0.5, 1.1, 90]] };
  // His: the entry, the living room, the kitchen, the passage, the bath, the bedroom, and into her room.
  const his: Scenario['way'] = { house: 'blue', points: [[0, -4, 1], [0, 0.6, 0], [-0.2, 1.3, 6], [1.5, 1.45, 0], [2.6, 2.4, 14], [3.6, 3.6, 0], [2.6, 5.4, 14], [0.4, 4.6, 0], [-0.5, 4.5, 3], [-0.95, 6, 5], [-0.95, 4.6, 0], [-2.6, 5, 8], [-0.6, 4.5, 0], [-0.5, 2.55, 2], [-2.4, 1.8, 90]] };
  // The new ones, read off their floors: through every room and out again.
  const through: Record<string, Point[]> = {
    couple: [[0, -4, 1], [0, 0.6, 0], [0, 1.6, 6], [2.5, 2.6, 8], [1.2, 3.6, 0], [1.2, 5.4, 8], [-1.2, 5.6, 5], [-1.72, 4.4, 0], [-1.72, 3.7, 0], [-3.7, 3.7, 0], [-3.7, 5.6, 6], [-3.7, 3.7, 0], [-5.8, 3.7, 0], [-6.6, 2.6, 60]],
    dark: [[0, -4, 1], [0, 0.6, 0], [0, 1.8, 8], [1.7, 1.85, 6], [1.7, 4.4, 6], [4.2, 4.5, 0], [6, 4.5, 8], [4.2, 4.5, 0], [0.8, 4.2, 0], [-1.15, 4.2, 0], [-1.15, 5.8, 6], [-1.15, 4.2, 0], [-6, 4.2, 60]],
    engineer: [[0, -4, 1], [0, 0.6, 0], [0.4, 1.4, 5], [2.0, 1.7, 12], [2.05, 5, 0], [2.4, 6.8, 6], [0.6, 7, 0], [0.6, 4, 0], [0.2, 2.5, 0], [-2.2, 2.45, 60]],
  };
  const inside = (house: string, more: Partial<Scenario> = {}): Scenario => ({ at: street, seconds: 80, real: true, way: { house, points: through[house] }, ...more });
  const hers = (seconds: number, kinds: string[], points: Point[], more: Partial<Scenario> = {}): Scenario => ({ at: street, seconds, real: true, only: 'things', kinds, way: { house: 'grandmother', points }, ...more });
  const PARTY: Point[] = [[0, -9, 2], [0, -1, 3], [0, 1.6, 5], [2.4, 1.8, 0], [3, 2.6, 12], [1.8, 1.8, 0], [-0.2, 2, 0], [-0.2, 5.6, 0], [-3.4, 5.6, 5], [-4.6, 3.4, 0], [-7.6, 3.4, 12], [-4.6, 3.4, 0], [-3.4, 5.6, 2], [-0.4, 5.6, 0], [2.4, 6.2, 5], [-0.2, 5.6, 0], [-0.8, 7.4, 0], [-0.8, 11.5, 90], [-0.8, 12, 0]];
  const TEACHERS: Point[] = [[0, -4, 1], [0, 0.6, 0], [-0.4, 1.1, 4], [-3.2, 1.2, 0], [-3.4, 3.2, 9], [-3.2, 1.2, 0], [-1.2, 1.2, 0], [-1.2, 1.9, 0], [-1.2, 5.1, 0, 2.7], [-0.2, 5.6, 8, 2.7], [-1.2, 5.3, 0, 2.7], [-1.2, 5.1, 0, 2.7], [-1.2, 1.9, 0], [-1.2, 1.2, 0], [-3.2, 1.2, 0], [-3.2, 6, 1], [-0.8, 6, 90], [-0.8, 7, 0]];
  const BACKS: Record<string, Point[]> = Object.fromEntries(([['ladder', -0.9, 7.5, 0.4, 5.6], ['grandmother', 0.3, 7.3, 0.4, 5.8], ['blue', 0.2, 7.3, 1.6, 5.6], ['couple', 1.3, 7.8, 2.4, 5.8], ['dark', 1.5, 7.4, 2.4, 5.2], ['candles', 1.6, 8, 3, 5.8], ['engineer', 2.2, 8.2, 3.4, 5.8], ['party', -0.8, 7.8, -0.4, 4.4]] as const).map(([n, r, b, x, y]) => [n, [[x, y, 9], [r, b - 0.6, 5], [r, b + 1.6, 10], [r, b - 0.6, 1], [x, y, 9]]]));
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
stairsfeet: { at: street, seconds: 32, real: true, only: 'near', way: { house: 'grandmother', points: [[0.2, 0.9, 2], [0.5, 1.33, 0], [0.5, 4.27, 0, 2.7], [0.5, 4.8, 3, 2.7], [0.5, 4.27, 0, 2.7], [0.5, 1.33, 0], [0.2, 0.6, 9]] } }, stairs: { at: street, seconds: 32, real: true, way: { house: 'grandmother', points: [[0.2, 0.9, 2], [0.5, 1.33, 0], [0.5, 4.27, 0, 2.7], [0.5, 4.8, 3, 2.7], [0.5, 4.27, 0, 2.7], [0.5, 1.33, 0], [0.2, 0.6, 9]] } },
    couplein: inside('couple'), couplefeet: inside('couple', { only: 'near' }), darkin: inside('dark'), darkfeet: inside('dark', { only: 'near' }), engineerin: inside('engineer'), engineerfeet: inside('engineer', { only: 'near' }),
    bells: { at: street, seconds: 30, bells: [4, 0.6, 20] },
    tree: { at: [tree.x, tree.z + 9, 0, 0], seconds: 80, keys: [[0, 'KeyM']] },
    // What passes over: by itself, in the street, from the other side with the head turning after it, under a roof; and the dark street, as the page has it, from the road, a lawn and either house.
    call: { at: street, seconds: 32, real: true, only: 'things', kinds: ['none'], over: [2, 1] }, quiet: { at: street, seconds: 32, real: true }, quiettaped: { at: street, seconds: 32, real: true, hold: [-1] }, pass: { at: street, seconds: 32, real: true, over: [2, 1] }, passtaped: { at: street, seconds: 32, real: true, over: [2, 1], hold: [-1] },
    passturn: { at: street, seconds: 32, real: true, only: 'things', kinds: ['none'], over: [2, -1], glide: (t) => [street[0], street[1], street[2] + 1.4 - 2.8 * smooth(4, 24, t), 0] },
    passhome: { at: street, seconds: 32, real: true, over: [2, 1], way: { house: 'ladder', points: [[-0.1, 1.8, 90], [0, 0, 0]] } },
    callhome: { at: street, seconds: 32, real: true, only: 'things', kinds: ['none'], over: [2, 1], way: { house: 'ladder', points: [[-0.1, 1.8, 90], [0, 0, 0]] } }, callheld: { at: street, seconds: 32, real: true, only: 'things', kinds: ['none'], over: [2, 1], hold: [-1] },
    outage: { at: street, seconds: 80, real: true, cut: 6, over: [13.5, 1] }, outagealone: { at: street, seconds: 80, real: true, only: 'things', cut: 6 }, outagelawn: { at: before(plan, house('kids'), 0, 9), seconds: 50, real: true, cut: 6 },
    outagelamp: { at: [lamp.x + 2, lamp.z + 3, 0, 0], seconds: 40, real: true, only: 'things', cut: 4 }, outagehome: { at: street, seconds: 50, real: true, cut: 12, way: { house: 'ladder', points: [[0.2, 5.6, 90], [0, 0, 0]] } },
    // Deep in the woods: the hush there, against the hush at their edge, everything, and the little tree.
    edge: { at: [-104, 0, 0, 0], seconds: 30, real: true, only: 'world', kinds: ['none'], cover: 0.75 }, deep: { at: [-157, 60, 0, 0], seconds: 30, real: true, only: 'world', kinds: ['none'], cover: 1 }, deepwas: { at: [-157, 60, 0, 0], seconds: 30, real: true, only: 'world', kinds: ['none'], cover: 0.79 }, deeplong: { at: [-157, 60, 0, 0], seconds: 240, real: true, only: 'world', kinds: ['none'], cover: 1 },
    spruce: { at: [-157, 4, 0, 0], seconds: 40, real: true, only: 'things', kinds: ['spruce'], cover: 1, glide: (t) => [-157, -6 + 9 - 7.7 * smooth(1, 9, t), 0, 0] }, sprucewhole: { at: [-157, 4, 0, 0], seconds: 40, real: true, cover: 1, glide: (t) => [-157, -6 + 9 - 7.7 * smooth(1, 9, t), 0, 0] },
    // The park and a doorstep as the page has them.
    swings: { at: [swing.x, swing.z + 4, 0, 0], seconds: 24, real: true, only: 'things', kinds: ['creak'] }, booth: { at: [phone.x, phone.z + 1.2, 0, 0], seconds: 30, real: true, only: 'things', kinds: ['payphone'], cut: 6 }, circle: { at: [tree.x, tree.z + 4, 0, 0], seconds: 30, real: true, only: 'things', kinds: ['train'] },
    hinge: { at: before(plan, house('dark'), 0, 2), seconds: 60, real: true, only: 'things', kinds: ['hinge'] },
    // Where nobody is at home: the lamp's timer, and the tap.
    vacant: { at: street, seconds: 60, real: true, off: ['dark', 14, 40], way: { house: 'dark', points: [[0, -1.5, 1], [0, 0.6, 1], [0, 1.85, 2], [1.7, 1.85, 24], [0, 1.85, 1], [-0.2, 4.2, 6], [-4.7, 4.2, 9]] } },
    timer: { at: street, seconds: 24, real: true, only: 'things', kinds: ['timer'], off: ['dark', 8, 18], way: { house: 'dark', points: [[2, 2, 90], [2.1, 2.2, 0]] } }, tap: { at: street, seconds: 24, real: true, only: 'things', kinds: ['tap'], way: { house: 'dark', points: [[2, 2, 90], [2.1, 2.2, 0]] } },
    // At the party: from the street up to the door, the hall, the living room, the kitchen, the garage, and round again to the picture, whose lamp goes off behind one; and out to the fire.
    partyin: { at: street, seconds: 108, real: true, deeds: [[87, 'party', 'flash']], way: { house: 'party', points: PARTY } },
    partyalone: { at: street, seconds: 108, real: true, only: 'things', deeds: [[87, 'party', 'flash']], way: { house: 'party', points: PARTY } },
    partystreet: { at: before(plan, house('party'), 2, 26), seconds: 40, real: true, glide: (t) => before(plan, house('party'), 2, 26 - 21 * smooth(2, 32, t)) },
    partycost: { at: street, seconds: 30, real: true, way: { house: 'party', points: [[-3, 3.4, 90], [-3, 3, 0]] } },
    ...Object.fromEntries((['none', 'disc', 'band', 'amp', 'tub', 'pan', 'fire', 'line', 'nextdoor'] as const).map((k) => [`partycost_${k}`, { at: street, seconds: 12, real: true, kinds: [k], way: { house: 'party', points: [[-3, 3.4, 90], [-3, 3, 0]] } } satisfies Scenario])),
    flash: { at: street, seconds: 12, real: true, deeds: [[5, 'party', 'flash']], way: { house: 'party', points: [[2.6, 6.2, 2.5], [0.2, 5.4, 0], [-0.2, 3, 90], [0, 3, 0]] } },
    // At the two teachers': the library and her page, the tall clock, up, and what gives below; down, in behind the books, where the pen stops.
    candlesin: { at: street, seconds: 92, real: true, deeds: [[32, 'candles', 'up']], way: { house: 'candles', points: TEACHERS } },
    candlesalone: { at: street, seconds: 92, real: true, only: 'things', deeds: [[32, 'candles', 'up']], way: { house: 'candles', points: TEACHERS } },
    // The engine goes over whoever comes in, round his house, and out over the garden; the power goes at 40.
    engine: { at: street, seconds: 60, real: true, only: 'things', kinds: ['engine', 'relay'], rolls: 'track', cut: 44, way: { house: 'engineer', points: [[0, -3, 1], [0, 1.6, 30], [2, 3, 90], [2, 5, 0]] } },
    engineerround: { at: street, seconds: 70, real: true, rolls: 'track', deeds: [[40, 'engineer', 'home']], way: { house: 'engineer', points: [[0, -3, 1], [0, 0.6, 0], [0.4, 1.8, 14], [-2.4, 2.4, 12], [0.4, 2.5, 0], [0.6, 6.4, 90], [2, 6.4, 0]] } },
    // From the kitchen to the door at the back, on its step, and in again: how the garden is heard through it.
    ...Object.fromEntries(Object.entries(BACKS).map(([n, points]) => [`back_${n}`, { at: street, seconds: 44, real: true, way: { house: n, points } } satisfies Scenario])),
    receiver: { at: street, seconds: 34, real: true, way: { house: 'party', points: [[-4, 3.6, 4], [-3.05, 3.85, 90], [-2.7, 3.85, 0]] } },
    bags: { at: before(plan, house('dinner'), 0, 12), seconds: 30, real: true, glide: (t) => before(plan, house('dinner'), 0, 12 - 8 * smooth(2, 26, t)) },
    clayman: { at: street, seconds: 24, real: true, deeds: [[5, 'ladder', 'he goes out'], [14, 'ladder', 'he goes up']], way: { house: 'ladder', points: [[-1, 6.2, 90], [-1, 6, 0]] } },
    // Behind the houses.
    ...Object.fromEntries((['blue', 'ladder', 'grandmother', 'couple', 'dark', 'candles', 'party', 'engineer'] as const).map((n) => [`yard_${n}`, { at: street, seconds: 40, real: true, ...(n === 'engineer' ? { rolls: 'garden' as const } : {}), way: { house: n, points: [[0, 11, 14], [n === 'party' ? -1.6 : 1, 13.2, 90], [1, 16, 0]] } } satisfies Scenario])),
    harp: { at: street, seconds: 30, real: true, only: 'things', kinds: ['back_harp'], way: { house: 'blue', points: [[0, 11, 90], [0, 12, 0]] } }, campfire: { at: street, seconds: 20, real: true, only: 'things', kinds: ['campfire'], way: { house: 'party', points: [[-0.8, 11.5, 90], [-1.6, 13, 0]] } },
    // The telephone in his kitchen: out of her room and through the passage as it rings, up to it; from her room, from his chair, from the bedroom; from the street; the power goes in the middle of it.
    ...Object.fromEntries((['callwalk', 'callalone'] as const).map((n) => [n, { at: street, seconds: 52, real: true, ...(n === 'callalone' ? { only: 'things' as const } : {}), deeds: [[5.6, 'blue', 'call']], way: { house: 'blue', points: [[-2.4, 1.8, 3], [-0.55, 2.55, 0], [-0.5, 4.5, 0], [0.8, 4.9, 90], [0.7, 4.4, 0]] } } satisfies Scenario])),
    ...Object.fromEntries(([['callmusic', [[-2.4, 1.8, 0]]], ['callliving', [[-0.5, 1.4, 0], [2.4, 1.5, 0], [2.4, 2.4, 0]]], ['callbed', [[-0.5, 4.5, 0], [-3, 4.6, 0]]], ['callstreet', [[0, 0.6, 0], [0, -9, 0]]]] as [string, Point[]][]).map(([n, there]) => [n, { at: street, seconds: 50, real: true, deeds: [[5.6, 'blue', 'call']], way: { house: 'blue', points: [[-2.4, 1.8, 3], [-0.55, 2.55, 0], ...there, [...there[there.length - 1].slice(0, 2), 90] as unknown as Point, [0, 3, 0]] } } satisfies Scenario])),
    callcut: { at: street, seconds: 34, real: true, cut: 19, deeds: [[5.6, 'blue', 'call']], way: { house: 'blue', points: [[-2.4, 1.8, 3], [-0.55, 2.55, 0], [-0.5, 4.5, 0], [0.8, 4.9, 90], [0.7, 4.4, 0]] } },
    // The low chair in her room: to it, a while there, a step or two; off to the living room and back. The same with the telephone in between.
    ...Object.fromEntries((['lowchair', 'lowchairalone'] as const).map((n) => [n, { at: street, seconds: 58, real: true, ...(n === 'lowchairalone' ? { only: 'things' as const, kinds: ['piano'] } : {}), deeds: [[31, 'blue', 'away']], way: { house: 'blue', points: [[-0.5, 1.4, 1], [-0.5, 2.5, 0], [-2.2, 2, 0], [-3.7, 1, 9], [-3.2, 1.2, 3], [-3.7, 1, 4], [-1.6, 2.4, 0], [-0.5, 2.5, 0], [-0.4, 1.5, 0], [1.8, 1.5, 1], [-0.4, 1.5, 0], [-0.5, 2.5, 0], [-2.2, 2, 0], [-3.7, 1, 90], [-3, 1, 0]] } } satisfies Scenario])),
    lowchaircall: { at: street, seconds: 60, real: true, only: 'things', deeds: [[5, 'blue', 'call'], [6, 'blue', 'away']], way: { house: 'blue', points: [[-2.2, 2, 1], [-0.5, 2.5, 1], [-2.2, 2, 1], [-3.7, 1, 12], [-2.2, 2, 8], [-3.7, 1, 14], [-2.2, 2, 3], [-3.7, 1, 90], [-3, 1, 0]] } },
    // The girl's house: by the low table till one has looked in on the baby's room, and by it again; from the kitchen the paper, the finger, the foil.
    babyphone: { at: street, seconds: 34, real: true, deeds: [[15, 'ladder', 'looked in']], way: { house: 'ladder', points: [[-1.4, 2.4, 14], [-3, 3.6, 0], [-1.4, 2.4, 90], [-1.4, 3, 0]] } },
    meanwhile: { at: street, seconds: 40, real: true, deeds: [[3, 'ladder', 'wrapped'], [15, 'ladder', 'somebody drew'], [26, 'ladder', 'she was home']], way: { house: 'ladder', points: [[-3, 3.4, 90], [-3.2, 3.4, 0]] } },
    // The young couple's: from the living room the mallet, from the hall the bolt, from the dining room the mug.
    couplebuilt: { at: street, seconds: 12, real: true, deeds: [[3, 'couple', 'built']], way: { house: 'couple', points: [[2, 2.4, 90], [2.4, 2.4, 0]] } }, couplefetched: { at: street, seconds: 12, real: true, deeds: [[3, 'couple', 'fetched']], way: { house: 'couple', points: [[-3.6, 3.7, 90], [-4, 3.7, 0]] } }, couplepoured: { at: street, seconds: 12, real: true, deeds: [[3, 'couple', 'poured']], way: { house: 'couple', points: [[-1.2, 5.6, 90], [-1.6, 5.6, 0]] } },
    // Where nobody is at home: into the kitchen, he speaks; the lamp goes out in the middle of it, and comes on; out and in again. The street's own cut. And from the hall.
    tape: { at: street, seconds: 58, real: true, off: ['dark', 27, 36], way: { house: 'dark', points: [[0, 1.8, 2], [2.2, 1.9, 34], [0, 1.9, 3], [2.2, 1.9, 90], [2.4, 1.9, 0]] } },
    tapecut: { at: street, seconds: 60, real: true, cut: 8, way: { house: 'dark', points: [[0, 1.8, 1], [2.2, 1.9, 90], [2.4, 1.9, 0]] } }, tapehall: { at: street, seconds: 34, real: true, way: { house: 'dark', points: [[2, 1.9, 1], [0.4, 1.9, 0], [-0.2, 4.1, 90], [-1, 4.1, 0]] } },
    draught: { at: street, seconds: 14, real: true, deeds: [[3, 'dark', 'draught']], way: { house: 'dark', points: [[-3.4, 4.2, 90], [-3.8, 4.2, 0]] } }, tapeall: { at: street, seconds: 168, real: true, way: { house: 'dark', points: [[2.2, 1.9, 15], ...Array.from({ length: 6 }, (): Point[] => [[0.2, 1.9, 0.5], [2.2, 1.9, 20]]).flat(), [2.4, 1.9, 0]] } }, tapegarage: { at: street, seconds: 34, real: true, off: ['dark', 24, 30], way: { house: 'dark', points: [[2.2, 1.9, 2.6], [1.7, 3.6, 0], [4.2, 4.5, 0], [6, 4.5, 90], [6.4, 4.5, 0]] } },
    // The signalman's: the train put elsewhere twice; a lamp on the board from the hall, and from before it; and by the red signal at the foot of the stairs.
    leaps: { at: street, seconds: 16, real: true, only: 'things', kinds: ['engine'], rolls: 'track', leaps: [5, 10], way: { house: 'engineer', points: [[2, 2, 90], [2, 3, 0]] } },
    board: { at: street, seconds: 16, real: true, deeds: [[4, 'engineer', 'packet sent'], [14, 'engineer', 'packet found']], way: { house: 'engineer', points: [[0.5, 2.4, 6], [2, 1.6, 0], [6.8, 1.8, 90], [7, 1.8, 0]] } },
    sleeper: { at: street, seconds: 16, real: true, way: { house: 'engineer', points: [[0.4, 1.4, 2], [0, 2.4, 90], [-0.3, 2.8, 0]] } },
    // Her receiver: into the room, up to the telephone, away and back; from her window it is nothing. And the signalman's bench: before the garden and after it.
    offhook: { at: street, seconds: 40, real: true, way: { house: 'grandmother', points: [[0, 0.6, 0], [1.7, 1.2, 1], [2.75, 1.7, 1], [2.86, 1.75, 90], [3.4, 1.4, 0]] } },
    branch: { at: street, seconds: 62, real: true, deeds: [[42, 'engineer', 'home']], way: { house: 'engineer', points: [[0.4, 2, 1], [-1.1, 2.45, 0], [-2.4, 2.6, 34], [0.4, 2.4, 3], [-2.4, 2.6, 90], [-3, 2.8, 0]] } },
    branchhall: { at: street, seconds: 40, real: true, way: { house: 'engineer', points: [[0.4, 2, 1], [-1.4, 2.45, 1], [0.4, 2.4, 0], [2, 2, 90], [3, 2, 0]] } },
    // The radio in theirs: from the front door through the hall into the kitchen, and there; from the hall, from the cot; through a power cut; and a whole night of it.
    radiowalk: { at: street, seconds: 60, real: true, way: { house: 'couple', points: [[0, -4, 1], [0, 0.6, 0], [0, 1.6, 3], [1.2, 3.6, 0], [1.4, 5.4, 90], [2.4, 6.4, 0]] } },
    ...Object.fromEntries(([['radiohall', -1.7, 3.7], ['radionursery', -6.6, 2.6], ['radioliving', 2.5, 2.6], ['radiokitchen', 1.6, 5.6], ['radioclose', 5.3, 6.5], ['radiostreet', 1, -9]] as const).map(([n, r, b]) => [n, { at: street, seconds: 45, real: true, way: { house: 'couple', points: [[r, b, 90], [r + 0.4, b + 0.4, 0]] } } satisfies Scenario])),
    radiocut: { at: street, seconds: 62, real: true, cut: 14, way: { house: 'couple', points: [[1.6, 5.6, 90], [2, 6, 0]] } },
    radionight: { at: street, seconds: 400, real: true, only: 'things', kinds: ['nightradio'], way: { house: 'couple', points: [[1.6, 5.6, 900], [2, 6, 0]] } },
    // The voices, each from two and a half metres in its own room through the camcorder, by itself: faced, on the right, behind, on the left. With `_all` everything else sounds too; `_bare` is without the camcorder.
    ...Object.fromEntries(Object.entries(VOICES).flatMap(([n, v]) => [['', 0], ['', 90], ['', 180], ['', 270], ['_all', 0], ['_bed', 0], ['_bare', 0], ['_bare', 90], ['_bare', 180], ['_bare', 270]].map(([how, deg]) => [`v_${n}${how}_${deg}`, { at: street, seconds: v.seconds, real: true, hold: how === '_bare' ? undefined : [-1], ...(how === '_all' ? {} : how === '_bed' ? { kinds: ['none'] } : { only: 'things' as const, kinds: [v.kind] }), deeds: v.deeds, facing: [v.kind, deg as number], way: { house: v.house, points: v.points } } satisfies Scenario]))),
    // Turning round slowly on the spot while somebody speaks, with everything else.
    ...Object.fromEntries(Object.entries(VOICES).map(([n, v]) => [`turn_${n}`, { at: street, seconds: v.seconds, real: true, hold: [-1], deeds: v.deeds, facing: [v.kind, 0, 30], way: { house: v.house, points: v.points } } satisfies Scenario])),
    // The night radio through walls: from the living room, the hall and the nursery, looking straight at where it stands, so what comes by a doorway comes from one side; from the step, looking past the door; and through the door on foot.
    ...Object.fromEntries(([['living', 2.5, 2.6], ['hall', -1.7, 3.7], ['nursery', -6.6, 2.6], ['step', -0.9, -1.2], ['lawn', 0, -5]] as const).map(([n, r, b]) => [`vw_${n}`, { at: street, seconds: 30, real: true, hold: [-1], only: 'things', kinds: ['nightradio'], facing: ['nightradio', 0], way: { house: 'couple', points: [[r, b, 90], [r, b + 0.1, 0]] } } satisfies Scenario])),
    // His breath: at rest, walking, running for a minute and more, and getting it back; standing in the cold; in from it, and the lights go out. `alone` is without boots and town.
    ...Object.fromEntries(['', 'alone'].flatMap((how) => { const more: Partial<Scenario> = how ? { only: 'near', boots: -80 } : { hold: [-1] }; return [
      [`breathrun${how}`, { at: street, seconds: 170, real: true, keys: [[10, W], [30, 'ShiftLeft'], [105, `-${W}`], [105, '-ShiftLeft']], ...more } satisfies Scenario],
      [`breathcold${how}`, { at: street, seconds: 150, real: true, ...more } satisfies Scenario],
      [`breathhome${how}`, { at: street, seconds: 75, real: true, cut: 52, way: { house: 'ladder', points: [[0, -20, 12], [0, -1, 0], [0, 0.6, 0], [-0.1, 1.8, 90], [0, 2, 0]] }, ...more } satisfies Scenario]]; })),
    // The tin train under the tree, from two metres and a half and from the path.
    toytrain: { at: [tree.x, tree.z + 4, 0, 0], seconds: 30, real: true, only: 'things', kinds: ['train'] }, toytrainall: { at: [tree.x, tree.z + 7, 0, 0], seconds: 30, real: true, hold: [-1] },
    // Two walks of the same feet, as they are and five decibels softer.
    ...Object.fromEntries(([['boots', 0], ['bootssoft', -5]] as const).map(([n, boots]) => [n, { at: street, seconds: 42, real: true, boots, way: { house: 'grandmother', points: [[0, 0.6, 1], [-0.1, 1.1, 0], [-0.4, 4.3, 2], [-0.4, 5.6, 2], [-0.4, 4.3, 0], [0.5, 1.33, 0], [0.5, 4.27, 1, 2.7], [0.5, 1.33, 0], [1.8, 1.1, 0], [2.75, 1.9, 90], [3, 3, 0]] } } satisfies Scenario])),
    lampswitch: { at: street, seconds: 14, real: true, lamp: [3, 10], way: { house: 'dark', points: [[4, 4.4, 90], [4, 5, 0]] } },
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
    twelve: { at: street, seconds: 70, only: 'things', kinds: [], twelve: 1 }, twelvewhole: { at: street, seconds: 60, real: true, twelve: 4 }, twelvedark: { at: street, seconds: 70, real: true, cut: 2, twelve: 12 }, twelvetaped: { at: street, seconds: 60, real: true, twelve: 4, hold: [-1] },
    twelvewoods: { at: [-157, 60, 0, 0], seconds: 40, real: true, only: 'things', kinds: ['none'], cover: 1, twelve: 1 }, twelvehome: { at: street, seconds: 40, real: true, only: 'things', kinds: ['none'], twelve: 1, way: { house: 'ladder', points: [[-7, 5.6, 90], [-7, 5.2, 0]] } }, twelvetune: { at: [tree.x, tree.z + 7, 0, 0], seconds: 70, keys: [[0, 'KeyM']], twelve: 8 },
    horn: { at: street, seconds: 80, only: 'things', kinds: [], horn: 2 },
    // The camcorder: its works alone, everything through it, and going to and fro between it and one's own eyes.
    works: { at: street, seconds: 20, only: 'things', kinds: [], hold: [0.5, 18], zoom: zooming, ends: [[11, 1], [16, -1]], focus: (t) => there(t, 3.2, 3.3, 3.6, 4) * 0.9 + there(t, 5, 5.1, 5.2, 5.8) * 0.5 },
    taped: { at: street, seconds: 24, keys: [[1, W], [16, `-${W}`]], hold: [-1] },
    tapedwindow: { ...door(0, 3, 14, 0.9, 34), hold: [-1] },
    tapedhush: { at: street, seconds: 14, only: 'world', kinds: [], hold: [-1] },
    tapedzoom: { at: street, seconds: 20, keys: [[0.5, W], [18, `-${W}`]], hold: [-1], zoom: zooming, ends: [[11, 1], [16, -1]], focus: (t) => there(t, 3.2, 3.3, 3.6, 4) * 0.9 },
    flip: { at: street, seconds: 16, keys: [[0.5, W], [15, `-${W}`]], hold: [4, 11] },
    // The house one can walk into, and the neighbours.
    home: { at: street, seconds: 92, real: true, way: tour },
    hometaped: { at: street, seconds: 92, real: true, way: tour, hold: [-1] },
    homealone: { at: street, seconds: 92, real: true, way: tour, only: 'things' },
    homefeet: { at: street, seconds: 92, real: true, way: tour, only: 'near' },
    homecut: { at: street, seconds: 60, real: true, cut: 22, way: { house: 'ladder', points: [[0, -3, 0], [-0.1, 1.8, 90], [0, 0, 0]] } },
    fridge: { at: street, seconds: 12, real: true, only: 'things', kinds: ['fridge'], way: { house: 'ladder', points: [[1, 6, 90], [1, 6.4, 0]] } },
    monitor: { at: street, seconds: 12, real: true, only: 'things', kinds: ['monitor'], way: { house: 'ladder', points: [[-7.8, 5.2, 90], [-7.8, 5.6, 0]] } },
    strings: { at: street, seconds: 12, real: true, only: 'things', kinds: ['strings'], way: { house: 'ladder', points: [[-0.6, 1.9, 90], [-0.6, 2, 0]] } },
    blower: { at: street, seconds: 60, real: true, only: 'things', kinds: ['duct'], way: { house: 'ladder', points: [[-0.1, 1.8, 90]] } },
    hometv: { at: street, seconds: 30, real: true, only: 'things', kinds: ['feed'], way: { house: 'ladder', points: [[0.3, 1.8, 6], [-3, 2, 6], [-1, 2, 90]] } },
    homehush: { at: street, seconds: 24, real: true, only: 'world', kinds: ['none'], way: { house: 'ladder', points: [[0, 1.2, 10], [0.2, 6.4, 90]] } },
    homeradio: { at: street, seconds: 22, real: true, only: 'things', kinds: ['music'], way: tour }, homequiet: { at: street, seconds: 16, real: true, only: 'world', kinds: ['none'], hold: [-1], way: { house: 'ladder', points: [[-0.1, 1.8, 90], [0, 2, 0]] } },
    bathfeet: { at: street, seconds: 24, real: true, only: 'near', way: { house: 'ladder', points: [[-3, 3.8, 1], [-5.5, 3.8, 0], [-5.5, 3, 0], [-5.5, 0.9, 3], [-5.5, 3.8, 0], [-3, 3.8, 5]] } },
    // The grandmother's.
    gran: { at: street, seconds: 122, real: true, way: visit }, grantaped: { at: street, seconds: 122, real: true, way: visit, hold: [-1] }, granalone: { at: street, seconds: 122, real: true, way: visit, only: 'things' }, granfeet: { at: street, seconds: 122, real: true, way: visit, only: 'near' },
    grancut: { at: street, seconds: 60, real: true, cut: 20, way: { house: 'grandmother', points: [[-1, 6, 90], [0, 0, 0]] } },
    granhush: { at: street, seconds: 30, real: true, only: 'world', kinds: ['none'], way: { house: 'grandmother', points: [[-0.1, 1.2, 8], [2.4, 1.2, 8], [-0.1, 1.2, 0], [-0.4, 4.9, 0], [-0.6, 5.8, 90]] } },
    granchair: { at: street, seconds: 20, real: true, only: 'world', kinds: ['none'], way: { house: 'grandmother', points: [[3, 2.1, 90], [3.3, 1.6, 0]] } }, granstove: { at: street, seconds: 20, real: true, only: 'world', kinds: ['none'], way: { house: 'grandmother', points: [[-1, 6, 90], [-1, 6.3, 0]] } },
    granstairs: { at: street, seconds: 16, real: true, only: 'near', way: { house: 'grandmother', points: [[-0.1, 0.9, 1], [0.5, 1.2, 0], [0.5, 1.85, 2], [0.5, 1.2, 0], [-0.4, 2.2, 0], [-0.4, 3.2, 1], [-0.4, 2.2, 0], [-0.4, 3.2, 90]] } },
    mantel: hers(30, ['mantel'], [[2.8, 2.4, 14], [-0.1, 1.1, 90]]), radiator: hers(180, ['radiator'], [[2.6, 1.6, 200], [2.6, 1.7, 0]]), icebox: hers(110, ['icebox'], [[-1.4, 5.8, 200], [-1.4, 5.9, 0]]), kettle: hers(14, ['kettle'], [[-0.7, 6, 90], [-0.7, 6.3, 0]]),
    embers: hers(60, ['embers'], [[3.6, 3.6, 90], [4, 3.6, 0]]), pane: hers(30, ['pane', 'draft'], [[2.7, 1.2, 90], [2.7, 0.8, 0]]), alarm: hers(12, ['alarm'], [[-3.1, 1.5, 90], [-3.4, 1.5, 0]]),
    phoneline: hers(24, ['line'], [[2.0, 2.9, 4], [3, 2.1, 8], [2.0, 2.9, 90]]),
    party: story('party', 3.9, 'disc', 60), blue: story('blue', -1.7, 'runout'), engineer: story('engineer', 4.7, 'railway'), grandmother: story('grandmother', 2.9, 'mantel', 40), candles: story('candles', -3.8, 'fire'), static: story('icicles', -4.4, 'static'), loghouse: story('couple', 6, 'fire'),
    partywhole: { ...door(house('party'), 3.9, 20, 0.9, 40), real: true }, candleswhole: { ...door(house('candles'), -3.8, 20, 0.9, 30), real: true },
    town: { at: street, seconds: 12, only: 'things', kinds: ['furnace', 'hum'] },
    // The telephone in the park: from the street, never found; by itself; and gone to from thirty-seven metres.
    rings: { at: street, seconds: 125, real: true, cut: 3, over: [10.5, 1], rings: true }, ringsalone: { at: street, seconds: 125, real: true, only: 'things', kinds: ['payphone'], cut: 3, over: [10.5, 1], rings: true }, ringsfar: { at: before(plan, house('blue'), 0, 9), seconds: 60, real: true, only: 'things', kinds: ['payphone'], cut: 3, over: [10.5, 1], rings: true }, ringsheld: { at: street, seconds: 60, real: true, cut: 3, over: [10.5, 1], rings: true, hold: [-1] },
    found: { at: [phone.x - 34, phone.z + 14, 0, 0], seconds: 100, real: true, only: 'things', kinds: ['payphone'], cut: 1, over: [8.5, 1], rings: true, glide: (t) => { const k = smooth(36, 66, t); return [phone.x - 34 + 33.3 * k, phone.z + 14 - 13.4 * k, -1.18, 0]; } },
    foundheld: { at: [phone.x - 34, phone.z + 14, 0, 0], seconds: 100, real: true, hold: [-1], cut: 1, over: [8.5, 1], rings: true, glide: (t) => { const k = smooth(36, 66, t); return [phone.x - 34 + 33.3 * k, phone.z + 14 - 13.4 * k, -1.18, 0]; } },
    // Under her roof.
    granup: { at: street, seconds: 90, real: true, way: upstairs }, granupalone: { at: street, seconds: 90, real: true, way: upstairs, only: 'things' }, granupfeet: { at: street, seconds: 90, real: true, way: upstairs, only: 'near' }, eaves: hers(40, ['eaves'], [[-2, 4.6, 90, 2.7], [-2, 4.4, 0, 2.7]]),
    granuphush: { at: street, seconds: 24, real: true, only: 'world', kinds: ['none'], way: { house: 'grandmother', points: [[-2, 3.6, 90, 2.7], [-2, 3.4, 0, 2.7]] } },
    // The quiet man's: all of it, what is left when nothing sounds, and one thing at a time.
    bluein: { at: street, seconds: 90, real: true, way: his }, bluealone: { at: street, seconds: 90, real: true, way: his, only: 'things' }, bluefeet: { at: street, seconds: 90, real: true, way: his, only: 'near' }, bluehush: { at: street, seconds: 24, real: true, only: 'world', kinds: ['none'], way: { house: 'blue', points: [[-0.5, 2.6, 90], [-0.5, 3, 0]] } },
    groove: { at: street, seconds: 30, real: true, only: 'things', kinds: ['runout'], way: { house: 'blue', points: [[-0.5, 2.6, 14], [0, 1.4, 0], [1.4, 1.45, 0], [2, 2.4, 90]] } }, shelfclock: { at: street, seconds: 12, real: true, only: 'things', kinds: ['shelfclock'], way: { house: 'blue', points: [[2, 3, 90], [2, 3.2, 0]] } },
    baseboard: { at: street, seconds: 60, real: true, only: 'things', kinds: ['baseboard'], way: { house: 'blue', points: [[-2.6, 1.4, 90], [-2.6, 1.2, 0]] } }, bluecut: { at: street, seconds: 40, real: true, cut: 10, way: { house: 'blue', points: [[2, 2.4, 90], [2, 2, 0]] } },
    // Somebody at her piano: from the pavement; up the walk, in the entry, to her door, into the living room, and out again for two minutes and a half; and from the road when the power goes.
    pavement: { at: before(plan, house('blue'), 0, 12.2), seconds: 60, real: true, only: 'things', kinds: ['piano'] }, pavementbed: { at: before(plan, house('blue'), 0, 12.2), seconds: 30, real: true, kinds: ['none'] }, pavementwhole: { at: before(plan, house('blue'), 0, 12.2), seconds: 60, real: true },
    tuner: { at: street, seconds: 240, real: true, only: 'things', kinds: ['piano'], way: { house: 'blue', points: [[0, -12, 14], [0, -1, 0], [0, 0.5, 26], [-0.5, 1.9, 8], [-2.4, 1.7, 8], [-0.4, 2.2, 0], [0, 1.4, 0], [2, 2, 8], [0, 1.4, 0], [0, 0, 0], [0, -14, 200]] } },
    entry: { at: street, seconds: 40, real: true, way: { house: 'blue', points: [[0, 0.5, 90], [-0.4, 1.4, 0]] } }, entrybed: { at: street, seconds: 24, real: true, only: 'world', way: { house: 'blue', points: [[0, 0.5, 90], [-0.4, 1.4, 0]] } }, parlour: { at: street, seconds: 40, real: true, only: 'things', kinds: ['runout', 'shelfclock', 'piano'], way: { house: 'blue', points: [[2.4, 2.4, 90], [2.4, 2.6, 0]] } },
    tunercut: { at: before(plan, house('blue'), 0, 13), seconds: 50, real: true, cut: 14 },
    // A fire in every hearth that has one: from the pavement to the glass, and through a power cut; and the one that is only on television.
    hearths: { ...door(house('kids'), 5.2, 14, 1, 24), real: true, only: 'things', kinds: ['fire'] }, firecut: { at: before(plan, house('candles'), -3.7, 1), seconds: 24, real: true, only: 'things', kinds: ['fire'], cut: 8 }, logcut: { at: before(plan, house('couple'), 3.7, 1), seconds: 24, real: true, only: 'things', kinds: ['fire'], cut: 8 },
    // The music by itself, for each place it leans to.
    'tune-street': { at: street, seconds: 150, only: 'music', keys: [[0, 'KeyM']] },
    'tune-tree': { at: [tree.x, tree.z + 7, 0, 0], seconds: 150, only: 'music', keys: [[0, 'KeyM']] },
    'tune-woods': { at: [-20, 100, 0, 0], seconds: 100, only: 'music', cover: 1, keys: [[0, 'KeyM']] },
    'tune-cut': { at: [tree.x, tree.z + 7, 0, 0], seconds: 80, only: 'music', cut: 20, keys: [[0, 'KeyM']] },
    // Everything that can come together, at the loudest place: by the window, walking on the spot, with music.
    all: { at: before(plan, 0, 3, 1.2), seconds: 40, keys: [[0, 'KeyM'], [1, W], [1, 'ShiftLeft']], cut: 12, bells: [16, 0, 12], horn: 14 },
    allheld: { at: before(plan, 0, 3, 1.2), seconds: 40, keys: [[0, 'KeyM'], [1, W], [1, 'ShiftLeft']], cut: 12, bells: [16, 0, 12], horn: 5, hold: [-1], zoom: zooming, ends: [[11, 1], [16, -1]], focus: () => 0.9 },
    allhome: { at: street, seconds: 60, real: true, keys: [[0, 'KeyM']], horn: 3, bells: [16, 0, 12], cut: 50, hold: [2, 45], zoom: zooming, ends: [[11, 1], [16, -1]], focus: () => 0.9, way: tour },
    allgran: { at: street, seconds: 60, real: true, keys: [[0, 'KeyM']], horn: 3, bells: [16, 0, 12], cut: 50, hold: [2, 45], zoom: zooming, ends: [[11, 1], [16, -1]], focus: () => 0.9, way: visit },
  };
}

/** The page's own Sound on a real, muted clock: woken by a click, walked past everything, cut off and brought back. Says what went wrong, or how it stood at the end. */
export async function live(): Promise<string> {
  const plan = await read(), place = await real(), wrong: string[] = [], element = document.createElement('div');
  const complain = console.error;
  console.error = (...a: unknown[]) => { wrong.push(a.map((x) => (x instanceof Error ? x.stack ?? x.message : String(x))).join(' ')); };
  window.addEventListener('error', (e) => wrong.push(e.message)); window.addEventListener('unhandledrejection', (e) => wrong.push(String(e.reason)));
  const sound = new Sound(element, place), walker = new Walker(new PerspectiveCamera(), { height: () => 0, confine: () => undefined }, document.createElement('div'));
  walker.onStep = (s) => sound.step(s, ROAD, (['snow', 'carpet', 'wood', 'lino', 'tile', 'concrete'] as const)[Math.floor(performance.now() / 700) % 6]);
  const lots = plan.lots, begun = performance.now(), key = () => document.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyM' })), done = new Set<string>();
  const once = (name: string, at: number, t: number, what: () => void) => { if (t >= at && !done.has(name)) { done.add(name); what(); } };
  // Cut before anything has been woken, as may happen; then again in earnest.
  sound.cut();
  sound.camcorder(true); sound.inside(0); sound.zoom(0); sound.zoomEnd(1); sound.focus(0);
  element.click();
  let volts = 0;
  for (let t = 0; t < 14; t = (performance.now() - begun) / 1000) {
    once('up', 1.5, t, () => { volts = 1; for (let c = 1; c <= PARK; c++) sound.back(c); });
    once('music', 2, t, key);
    once('cut', 6, t, () => { sound.cut(); sound.cut(); volts = 0; });
    once('back', 7.5, t, () => { volts = 1; for (let c = 1; c <= PARK; c++) { sound.back(c); sound.back(c); } });
    once('bells', 8, t, () => sound.bells({ x: 10, z: -300 }, 5));
    once('twelve', 8.5, t, () => { sound.twelve(); sound.twelve(1); });
    // Taken up and put down again faster than anyone can, with the lens running.
    sound.camcorder(t < 9 ? Math.floor(t * 0.7) % 2 === 0 : Math.floor(t * 9) % 2 === 0);
    sound.zoom(Math.sin(t * 3)); sound.focus(t % 1); sound.inside(t > 4 ? smooth(4, 5, t) * smooth(13, 12, t) : 0);
    if (Math.floor(t * 60) % 40 === 0) sound.zoomEnd(t % 2 > 1 ? 1 : -1);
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
/** The place as the page has it. */
const real = async (house?: string): Promise<World> => {
  const crate = await openCrate('/world/world.crate'), world = heard({ head: crate.head as never, crate }), i = (world.lots ?? []).findIndex((l) => l.name === house);
  if (!house || house in OPEN || i < 0) return { ...world, open: undefined };
  // A new house, or one that is still being built: then its floors and what sounds in it are only in its builder's own list.
  const lot = world.lots![i], floors = [...world.floors ?? []], sources = [...world.sources], c = Math.cos(lot.yaw), n = Math.sin(lot.yaw);
  if (!floors.some((f) => f.circuit === i + 1 && f.kind !== 'snow')) {
    const draft = await Promise.any([`/out/kit/${house}_in.json`, `/out/v5/sound/draft/${house}_in.json`, `/out/v5/${house}/kit/${house}_in.json`].map(async (f) => (await fetch(f)).json() as Promise<Draft>)), put = (r: number, b: number): [number, number] => [lot.x + r * c - b * n, lot.z - r * n - b * c];
    for (const { poly, z, kind } of draft.floors) floors.push({ poly: poly.map(([r, b]) => put(r, b)), y: lot.y + z, kind, circuit: i + 1 });
    for (const { kind, at: [r, b, up] } of draft.sounds) { const [x, z] = put(r, b); sources.push({ kind, x, y: lot.y + up, z, circuit: i + 1 }); }
  }
  return { ...world, floors, sources, open: [...Object.keys(OPEN), house] };
};
/** What a builder writes down of a house (tools/kit), in its own axes. */
interface Draft { floors: { poly: [number, number][]; z: number; kind: Ground['kind'] }[]; sounds: { kind: Source['kind']; at: [number, number, number] }[] }
const read = async (): Promise<Plan> => (await fetch('/plan/plan.json')).json() as Promise<Plan>;

/** Plays a scenario through the real graph and the real walker, as fast as the machine can, into a 16-bit WAV. */
export async function listen(name: string, seed = 5, fps = 60): Promise<{ wav: string; share: number; steps: number[]; bad: number }> {
  const plan = await read(), s = scenarios(plan)[name], lot = plan.lots.find((l) => l.name === s?.way?.house), way = s?.way && lot && along(lot, s.way.points);
  if (!s) throw new Error('no such scenario');
  const rate = 48000, ctx = new OfflineAudioContext(2, s.seconds * rate, rate), shelf = new Shelf(), random = seeded(seed), place = s.real ? await real(s.way?.house) : neighborhood(plan), house = s.way && (known(place.lots ?? plan.lots, place.open, place.floors).get(s.way.house) ?? OPEN[s.way.house]), rooms = house && new Rooms(house);
  if (s.kinds && !s.real) place.sources = place.sources.filter((x) => s.kinds!.includes(x.kind));
  await Promise.all([shelf.decode(ctx, [...AMBIENCE, ...LATER, ...RARE, ...MUSIC]), Music.prepare(ctx)]);
  if (s.instead) for (const one of HAPPENS[s.instead[0]].says) if (one.what === s.instead[1]) one.what = s.instead[2];
  const mains = new Mains([...new Set(place.sources.map((x) => x.circuit))]), scape = new Soundscape(ctx, shelf, place, mains, random);
  if (s.boots) { const feet = scape as unknown as { steps: { out: AudioNode } }, softer = ctx.createGain(); softer.gain.value = 10 ** (s.boots / 20); softer.connect(scape.near); feet.steps.out = softer; }
  // The houses have had their say by now.
  if (s.kinds && s.real) { const { place: told } = scape as unknown as { place: World }; told.sources = told.sources.filter((x) => s.kinds!.includes(x.kind)); }
  for (const bus of ['near', 'world'] as const) if (s.only && s.only !== bus && !(s.only === 'things' && bus === 'world')) scape[bus].disconnect();
  if (s.only === 'things') scape.snow.disconnect();
  if (s.only === 'near' || s.only === 'music') scape.home.input.disconnect();
  // Another tab opening would take the focus, and the walker lets go of its keys when that happens.
  window.addEventListener('blur', (e) => e.stopImmediatePropagation(), true);
  const walker = new Walker(new PerspectiveCamera(), { height: () => 0, confine: () => undefined }, document.createElement('div')), under = s.under ?? ROAD;
  walker.place(...s.at);
  const who = { x: s.at[0], y: 1.62, z: s.at[1], yaw: s.at[2], pitch: s.at[3], speed: 0, breaths: 0, effort: 0, breathing: 0.2, depth: 0, air: undefined as Listener['air'] }, steps: number[] = [];
  walker.onStep = (step: Step) => { if (way) return; steps.push(ctx.currentTime); scape.step(step, under, who); };
  // On a way that is only told he breathes for himself.
  const body = way ? new Gait() : walker.body, still = { push: 0, slope: 0, turning: 0, pivoting: false };
  body.breath.seed = seed;
  const keys = [...(s.keys ?? [])], back = returns(seeded(seed + 1)), told = new Set<number>();
  const ends = [...(s.ends ?? [])], deeds = [...(s.deeds ?? [])], track = s.rolls ? ((await (await fetch('/out/v5/engineer/kit/engineer_in.json')).json()) as Record<'track' | 'garden', [number, number, number][]>)[s.rolls] : [];
  const leaps = [...(s.leaps ?? [])];
  let lit = 0, rolling = 1, run0 = s.rolls === 'garden' ? 3.3 : 0;
  let waited = 0, busy = 0, music = false, gone = false, rang = false, blown = false, struck = false, trodden = 0, was = 0;
  if (s.hold && s.hold[0] < 0) scape.camcorder.hold(true, true);
  const frame = (t: number) => {
    while (keys.length && keys[0][0] <= t) {
      const [, code] = keys.shift()!;
      if (code === 'KeyM') scape.play((music = !music)); else document.dispatchEvent(new KeyboardEvent(code[0] === '-' ? 'keyup' : 'keydown', { code: code.replace('-', '') }));
    }
    if (s.cut !== undefined && scape.calling && t - s.cut - waited > 20) waited += 1 / fps;
    const since = s.cut === undefined ? -1 : t - s.cut - waited;
    if (since >= 0 && !gone) { gone = true; mains.cut(); scape.cut(who, s.rings); body.breath.startle(); }
    if (gone) for (let c = 1; c <= PARK; c++) if (since > back[c] && !told.has(c)) { told.add(c); if (mains.back(c)) scape.back(c, who); }
    if (s.bells && t >= s.bells[0] && !rang) { rang = true; scape.bells(s.bells[1], s.bells[2], who); }
    if (s.over && t >= s.over[0] && !rang) { rang = true; scape.bells(comes(who.x, who.z, who.yaw, s.over[1]), 24, who); }
    while (deeds.length && t >= deeds[0][0]) { const [, h, n] = deeds.shift()!; scape.deed(h, n); }
    if (s.lamp) for (const [i, at] of s.lamp.entries()) if (t >= at && lit === i) { lit++; scape.lamp(!i, true); }
    if (s.rolls && lot && track.length) {
      const share = up(lot ? plan.lots.indexOf(lot) + 1 : 0, since, back) > 0.5 ? 1 : 0;
      if (leaps.length && t >= leaps[0]) { leaps.shift(); run0 += 5; }
      rolling += (share - rolling) * (1 - Math.exp(-1.6 / fps)); run0 += (0.36 * rolling) / fps;
      let d = run0, i = 0;
      const step = (k: number) => Math.hypot(...track[(k + 1) % track.length].map((v, a) => v - track[k][a]) as [number, number, number]);
      while (d > step(i)) { d -= step(i); i = (i + 1) % track.length; }
      const [r, b, h] = track[i], c = Math.cos(lot.yaw), n = Math.sin(lot.yaw);
      scape.rolls({ x: lot.x + r * c - b * n, y: lot.y + h, z: lot.z - r * n - b * c, rolling });
    }
    if (s.horn !== undefined && t >= s.horn && !blown) { blown = true; scape.train(); }
    if (s.twelve !== undefined && t >= s.twelve && !struck) { struck = true; scape.twelve(); }
    if (s.hold && s.hold[0] >= 0 && t >= s.hold[0]) scape.camcorder.hold(!(s.hold[1] && t >= s.hold[1]));
    if (s.zoom) scape.camcorder.zoom(ends.length && t >= ends[0][0] ? 0 : s.zoom(t));
    while (ends.length && t >= ends[0][0]) scape.camcorder.zoomEnd(ends.shift()![1]);
    if (s.focus) scape.camcorder.focus(s.focus(t));
    walker.body.breath.warm = 0; walker.update(1 / fps);
    if (s.glide) walker.place(...s.glide(t));
    Object.assign(who, { x: walker.position.x, z: walker.position.z, yaw: walker.yaw, pitch: walker.pitch, speed: Math.hypot(walker.velocity.x, walker.velocity.z), breaths: body.breaths, effort: body.effort, breathing: body.breathing, depth: body.depth(), air: body.breath.now });
    if (way && rooms && lot) {
      const { spot, right, back, high, speed, gone: far } = way(t);
      if (s.facing) { const it = place.sources.concat((scape as unknown as { place: World }).place.sources).filter((x) => x.kind === s.facing![0]).map((x) => [round(x.x - spot[0], plan.tile[0]), round(x.z - spot[1], plan.tile[1])]).sort((a, b) => Math.hypot(...a) - Math.hypot(...b))[0]; if (it) spot[2] = Math.atan2(-it[0], -it[1]) + ((s.facing[1] + (s.facing[2] ?? 0) * t) * Math.PI) / 180; }
      walker.place(...spot);
      Object.assign(who, { x: spot[0], z: spot[1], yaw: spot[2], speed: (was += (speed - was) * (1 - Math.exp(-6 / fps))) });
      body.breath.warm = scape.home.within; body.update(1 / fps, { ...still, speed: was, going: speed > 0 });
      // The older scenarios were measured with ears at the height of the street.
      if (lot.name !== 'ladder') who.y = lot.y + 1.62 + (back > 0 ? rooms.house.floor + high : 0);
      scape.home.within = smooth(-0.35, 0.55, back) * (rooms.house.backs?.length || back > rooms.house.extent[3] + 2 ? smooth(rooms.house.extent[3] + 0.35, rooms.house.extent[3] - 0.55, back) : 1);
      if (Math.floor(far) > trodden) { trodden++; steps.push(ctx.currentTime); scape.step({ x: who.x, z: who.z, heading: who.yaw, left: trodden % 2 > 0 }, under, who, rooms.surface(right, back, high)); }
    }
    const time = 20 + t, cover = typeof s.cover === 'function' ? s.cover(t) : s.cover ?? 0;
    scape.update(who, { gust: 1 + 0.9 * 0.37 * Math.cos(time * 0.37) + 0.4 * 0.91 * Math.cos(time * 0.91 + 1), underfoot: under, cover, volts: (c) => (s.off && plan.lots[c - 1]?.name === s.off[0] && time > s.off[1] && time < s.off[2] ? 0 : up(c, since, back)) });
  };
  frame(0);
  for (let i = 1; i < s.seconds * fps; i++) void ctx.suspend(i / fps).then(() => { const t0 = performance.now(); try { frame(i / fps); } catch (e) { console.error(e); } busy += performance.now() - t0; return ctx.resume(); });
  const t0 = performance.now(), sound = await ctx.startRendering(), spent = performance.now() - t0;
  walker.dispose();
  const { wav: file, bad } = await wav(sound);
  console.info(`${name}: script ${(busy / s.seconds / 10).toFixed(2)} %`);
  return { wav: file, share: spent / 10 / s.seconds, steps, bad };
}

/** 16 bits, two channels, in base64, from so many seconds in; and how many samples were too loud for it. */
export async function wav(sound: AudioBuffer, from = 0): Promise<{ wav: string; bad: number }> {
  const skip = Math.round(from * sound.sampleRate), rate = sound.sampleRate, l = sound.getChannelData(0).subarray(skip), r = sound.getChannelData(1).subarray(skip), pcm = new Int16Array(l.length * 2);
  let bad = 0;
  for (let i = 0; i < l.length; i++) {
    if (!(Math.abs(l[i]) < 1 && Math.abs(r[i]) < 1)) bad++;
    pcm[i * 2] = Math.max(-1, Math.min(1, l[i])) * 32767; pcm[i * 2 + 1] = Math.max(-1, Math.min(1, r[i])) * 32767;
  }
  const head = new DataView(new ArrayBuffer(44)), text = (at: number, v: string) => { for (let i = 0; i < v.length; i++) head.setUint8(at + i, v.charCodeAt(i)); };
  text(0, 'RIFF'); head.setUint32(4, 36 + pcm.byteLength, true); text(8, 'WAVEfmt '); head.setUint32(16, 16, true); head.setUint16(20, 1, true); head.setUint16(22, 2, true);
  head.setUint32(24, rate, true); head.setUint32(28, rate * 4, true); head.setUint16(32, 4, true); head.setUint16(34, 16, true); text(36, 'data'); head.setUint32(40, pcm.byteLength, true);
  const url = await new Promise<string>((done) => { const f = new FileReader(); f.onload = () => done(f.result as string); f.readAsDataURL(new Blob([head.buffer as ArrayBuffer, pcm])); });
  return { wav: url.slice(url.indexOf(',') + 1), bad };
}
