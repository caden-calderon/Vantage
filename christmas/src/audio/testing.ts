import { PerspectiveCamera } from 'three/webgpu';
import { seeded } from '../core/random';
import { type Step, Walker } from '../core/walker';
import { heard } from './heard';
import { Sound } from './index';
import { Mains } from './mains';
import { Music } from './music';
import type { World } from './neighborhood';
import type { Source } from './place';
import { HOUSES as OPEN, Rooms } from './open';
import { AMBIENCE, LATER, MUSIC, Shelf, smooth } from './shelf';
import { Soundscape } from './soundscape';
import type { Underfoot } from './steps';
import type { Lot } from './stories';
import { openCrate } from '../world/crate';

type Spot = [x: number, z: number, yaw: number, pitch: number];
/** What scripts/listen.mjs can play: where it starts, how long it lasts, and which keys go down (or up, with a minus) when. */
interface Scenario { at: Spot; seconds: number; keys?: [number, string][]; only?: 'near' | 'world' | 'things' | 'music'; under?: Underfoot; cover?: number | ((t: number) => number);
  /** Moves without walking, for what is heard along a way. */
  glide?: (t: number) => Spot;
  /** When the power goes. It comes back as it does on the page. */
  cut?: number; bells?: [at: number, from: number, seconds: number]; horn?: number;
  /** What passes over as world/omen.ts sends it: when, and from which side of where one looks. */
  over?: [at: number, side: -1 | 1];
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
  way?: { house: string; points: Point[] } }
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

/** Where one is on such a way, and which way one looks. */
function along(lot: Lot, points: Point[], pace = 0.95): (t: number) => { spot: Spot; right: number; back: number; high: number; speed: number; gone: number } {
  return (t) => {
    let gone = 0;
    for (let i = 0; ; i++) {
      const [r, b, stay, up = 0] = points[i], next = points[i + 1], at = (right: number, back: number, turn: number, speed: number, k = 0) => ({ right, back, high: up + ((next?.[3] ?? 0) - up) * k, speed, gone,
        spot: [lot.x + right * Math.cos(lot.yaw) - back * Math.sin(lot.yaw), lot.z - right * Math.sin(lot.yaw) - back * Math.cos(lot.yaw), lot.yaw - turn, 0] as Spot });
      const turn = next ? Math.atan2(next[0] - r, next[1] - b) : 0;
      if (t < stay || !next) return at(r, b, turn, 0);
      t -= stay;
      const far = Math.hypot(next[0] - r, next[1] - b), took = far / pace;
      if (t < took) { const k = t / took; gone += far * k; return at(r + (next[0] - r) * k, b + (next[1] - b) * k, turn, pace, k); }
      t -= took; gone += far;
    }
  };
}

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
  const hers = (seconds: number, kinds: string[], points: Point[], more: Partial<Scenario> = {}): Scenario => ({ at: street, seconds, real: true, only: 'things', kinds, way: { house: 'grandmother', points }, ...more });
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
    party: story('party', 3.9, 'party', 60), blue: story('blue', -1.7, 'runout'), engineer: story('engineer', 4.7, 'railway'), grandmother: story('grandmother', 2.9, 'mantel', 40), candles: story('candles', -3.8, 'fire'), static: story('icicles', -4.4, 'static'), loghouse: story('couple', 6, 'fire'),
    partywhole: { ...door(house('party'), 3.9, 20, 0.9, 40), real: true }, candleswhole: { ...door(house('candles'), -3.8, 20, 0.9, 30), real: true },
    town: { at: street, seconds: 12, only: 'things', kinds: ['furnace', 'hum'] },
    // The telephone in the park: from the street, never found; by itself; and gone to from thirty-seven metres.
    rings: { at: street, seconds: 125, real: true, cut: 3, over: [10.5, 1], rings: true }, ringsalone: { at: street, seconds: 125, real: true, only: 'things', kinds: ['payphone'], cut: 3, over: [10.5, 1], rings: true }, ringsfar: { at: before(plan, house('blue'), 0, 9), seconds: 60, real: true, only: 'things', kinds: ['payphone'], cut: 3, over: [10.5, 1], rings: true }, ringsheld: { at: street, seconds: 60, real: true, cut: 3, over: [10.5, 1], rings: true, hold: [-1] },
    found: { at: [phone.x - 34, phone.z + 14, 0, 0], seconds: 80, real: true, only: 'things', kinds: ['payphone'], cut: 1, over: [8.5, 1], rings: true, glide: (t) => { const k = smooth(36, 66, t); return [phone.x - 34 + 32 * k, phone.z + 14 - 13 * k, -1.18, 0]; } },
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
const real = async (): Promise<World> => { const crate = await openCrate('/world/world.crate'); return { ...heard({ head: crate.head as never, crate }), open: undefined }; };
const read = async (): Promise<Plan> => (await fetch('/plan/plan.json')).json() as Promise<Plan>;

/** Plays a scenario through the real graph and the real walker, as fast as the machine can, into a 16-bit WAV. */
export async function listen(name: string, seed = 5, fps = 60): Promise<{ wav: string; share: number; steps: number[]; bad: number }> {
  const plan = await read(), s = scenarios(plan)[name], lot = plan.lots.find((l) => l.name === s?.way?.house), way = s?.way && lot && along(lot, s.way.points), rooms = s?.way && new Rooms(OPEN[s.way.house]);
  if (!s) throw new Error('no such scenario');
  const rate = 48000, ctx = new OfflineAudioContext(2, s.seconds * rate, rate), shelf = new Shelf(), random = seeded(seed), place = s.real ? await real() : neighborhood(plan);
  if (s.kinds && !s.real) place.sources = place.sources.filter((x) => s.kinds!.includes(x.kind));
  await Promise.all([shelf.decode(ctx, [...AMBIENCE, ...LATER, ...MUSIC]), Music.prepare(ctx)]);
  const mains = new Mains([...new Set(place.sources.map((x) => x.circuit))]), scape = new Soundscape(ctx, shelf, place, mains, random);
  // The houses have had their say by now.
  if (s.kinds && s.real) { const { place: told } = scape as unknown as { place: World }; told.sources = told.sources.filter((x) => s.kinds!.includes(x.kind)); }
  for (const bus of ['near', 'world'] as const) if (s.only && s.only !== bus && !(s.only === 'things' && bus === 'world')) scape[bus].disconnect();
  if (s.only === 'things') scape.snow.disconnect();
  if (s.only === 'near' || s.only === 'music') scape.home.input.disconnect();
  // Another tab opening would take the focus, and the walker lets go of its keys when that happens.
  window.addEventListener('blur', (e) => e.stopImmediatePropagation(), true);
  const walker = new Walker(new PerspectiveCamera(), { height: () => 0, confine: () => undefined }, document.createElement('div')), under = s.under ?? ROAD;
  walker.place(...s.at);
  const who = { x: s.at[0], y: 1.62, z: s.at[1], yaw: s.at[2], pitch: s.at[3], speed: 0, breaths: 0, effort: 0, breathing: 0.2, depth: 0 }, steps: number[] = [];
  walker.onStep = (step: Step) => { if (way) return; steps.push(ctx.currentTime); scape.step(step, under, who); };
  const keys = [...(s.keys ?? [])], back = returns(seeded(seed + 1)), told = new Set<number>();
  const ends = [...(s.ends ?? [])];
  let waited = 0, busy = 0, music = false, gone = false, rang = false, blown = false, struck = false, trodden = 0, was = 0;
  if (s.hold && s.hold[0] < 0) scape.camcorder.hold(true, true);
  const frame = (t: number) => {
    while (keys.length && keys[0][0] <= t) {
      const [, code] = keys.shift()!;
      if (code === 'KeyM') scape.play((music = !music)); else document.dispatchEvent(new KeyboardEvent(code[0] === '-' ? 'keyup' : 'keydown', { code: code.replace('-', '') }));
    }
    if (s.cut !== undefined && scape.calling && t - s.cut - waited > 20) waited += 1 / fps;
    const since = s.cut === undefined ? -1 : t - s.cut - waited;
    if (since >= 0 && !gone) { gone = true; mains.cut(); scape.cut(who, s.rings); }
    if (gone) for (let c = 1; c <= PARK; c++) if (since > back[c] && !told.has(c)) { told.add(c); if (mains.back(c)) scape.back(c, who); }
    if (s.bells && t >= s.bells[0] && !rang) { rang = true; scape.bells(s.bells[1], s.bells[2], who); }
    if (s.over && t >= s.over[0] && !rang) { rang = true; scape.bells(comes(who.x, who.z, who.yaw, s.over[1]), 24, who); }
    if (s.horn !== undefined && t >= s.horn && !blown) { blown = true; scape.train(); }
    if (s.twelve !== undefined && t >= s.twelve && !struck) { struck = true; scape.twelve(); }
    if (s.hold && s.hold[0] >= 0 && t >= s.hold[0]) scape.camcorder.hold(!(s.hold[1] && t >= s.hold[1]));
    if (s.zoom) scape.camcorder.zoom(ends.length && t >= ends[0][0] ? 0 : s.zoom(t));
    while (ends.length && t >= ends[0][0]) scape.camcorder.zoomEnd(ends.shift()![1]);
    if (s.focus) scape.camcorder.focus(s.focus(t));
    walker.update(1 / fps);
    if (s.glide) walker.place(...s.glide(t));
    Object.assign(who, { x: walker.position.x, z: walker.position.z, yaw: walker.yaw, pitch: walker.pitch, speed: Math.hypot(walker.velocity.x, walker.velocity.z), breaths: walker.body.breaths, effort: walker.body.effort, breathing: walker.body.breathing, depth: walker.body.depth() });
    if (way && rooms && lot) {
      const { spot, right, back, high, speed, gone: far } = way(t);
      walker.place(...spot);
      Object.assign(who, { x: spot[0], z: spot[1], yaw: spot[2], speed: (was += (speed - was) * (1 - Math.exp(-6 / fps))) });
      // The older scenarios were measured with ears at the height of the street.
      if (lot.name !== 'ladder') who.y = lot.y + 1.62 + (back > 0 ? rooms.house.floor + high : 0);
      scape.home.within = smooth(-0.35, 0.55, back);
      if (Math.floor(far / 0.62) > trodden) { trodden++; steps.push(ctx.currentTime); scape.step({ x: who.x, z: who.z, heading: who.yaw, left: trodden % 2 > 0 }, under, who, rooms.surface(right, back, high)); }
    }
    const time = 20 + t, cover = typeof s.cover === 'function' ? s.cover(t) : s.cover ?? 0;
    scape.update(who, { gust: 1 + 0.9 * 0.37 * Math.cos(time * 0.37) + 0.4 * 0.91 * Math.cos(time * 0.91 + 1), underfoot: under, cover, volts: (c) => up(c, since, back) });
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
