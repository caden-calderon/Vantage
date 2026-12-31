import { type Board, type Box, type Flight, type Floor, HOUSES, type House, LIKE, type Room, Rooms, type Way } from './open';
import type { Surface } from './steps';
import { type Lot, into } from './stories';

/** A floor as the page stands on it (world/data.ts): its corners, how high it lies, what it is made of, and whose it is: the number of the lot, from 1. */
export interface Ground { poly: readonly (readonly [x: number, z: number])[]; y: number; kind: Surface; circuit: number }

/** A piece of floor in the house's own axes, cut into rectangles; `up` over the snow. */
interface Piece { boxes: Box[]; all: Box; area: number; up: number; kind: Surface }

/** Metres: a wall is thinner than any tread is deep; what a step up may be; and how near is touching. */
const WALL = 0.2, RISE = [0.1, 0.27], NEAR = 0.04;
/** Square metres: more is a landing one lives on. */
const TREAD = 1.1;

const wide = (b: Box) => b[2] - b[0], deep = (b: Box) => b[3] - b[1], holds = (b: Box, x: number, y: number) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3];
const fract = (v: number) => v - Math.floor(v);
/** The same spot always has the same quirks, 0 to 1. */
const quirk = (x: number, y: number, n: number) => fract(Math.sin(x * 127.1 + y * 311.7 + n * 74.7) * 43758.5453);

/** The rectangles between its corners' own lines that lie inside a shape with square corners. */
function boxes(poly: [number, number][]): Box[] {
  // The crate rounds to a millimetre and turns the house: corners that were in line are a hair apart.
  const lines = (k: 0 | 1) => poly.map((p) => p[k]).sort((a, b) => a - b).filter((v, i, all) => !i || v - all[i - 1] > 0.02), xs = lines(0), ys = lines(1), out: Box[] = [];
  const inside = (x: number, y: number) => poly.reduce((odd, [ax, ay], i) => { const [bx, by] = poly[(i + 1) % poly.length]; return ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax ? !odd : odd; }, false);
  for (let i = 1; i < xs.length; i++) for (let j = 1; j < ys.length; j++) if (inside((xs[i - 1] + xs[i]) / 2, (ys[j - 1] + ys[j]) / 2)) out.push([xs[i - 1], ys[j - 1], xs[i], ys[j]]);
  return out;
}

/** The line along which two rectangles meet, if it is long enough for a foot. */
function seam(a: Box, b: Box): [[number, number], [number, number]] | null {
  const l = Math.max(a[0], b[0]), r = Math.min(a[2], b[2]), f = Math.max(a[1], b[1]), k = Math.min(a[3], b[3]);
  if (r - l < -NEAR || k - f < -NEAR || Math.max(r - l, k - f) < 0.25) return null;
  return r - l > k - f ? [[l, (f + k) / 2], [r, (f + k) / 2]] : [[(l + r) / 2, f], [(l + r) / 2, k]];
}
function meet(a: Piece, b: Piece): [[number, number], [number, number]] | null { for (const p of a.boxes) for (const q of b.boxes) { const s = seam(p, q); if (s) return s; } return null; }

/** Everything that hangs together, by number. */
function groups<T>(all: T[], joined: (a: T, b: T) => boolean): T[][] {
  const out: T[][] = [], left = new Set(all);
  for (const first of all) {
    if (!left.delete(first)) continue;
    const one = [first];
    for (const a of one) for (const b of left) if (joined(a, b)) { left.delete(b); one.push(b); }
    out.push(one);
  }
  return out;
}

/** How much of a room answers, by what it is laid with and how large it is: a passage rings more than a parlour. */
const LIVE: Record<Floor, (area: number) => number> = { carpet: () => 0, wood: (a) => (a < 8 ? 0.42 : 0.2), lino: () => 0.5, tile: (a) => (a < 9 ? 1 : 0.6), concrete: () => 0.8 };

function pieces(lot: Lot, circuit: number, ground: Ground[]): Piece[] {
  return ground.filter((g) => g.circuit === circuit).map((g) => {
    const all = boxes(g.poly.map(([x, z]) => into(lot, x - lot.x, z - lot.z))), edge = (k: number, f: (...v: number[]) => number) => f(...all.map((b) => b[k]));
    return { boxes: all, all: [edge(0, Math.min), edge(1, Math.min), edge(2, Math.max), edge(3, Math.max)] as const, area: all.reduce((sum, b) => sum + wide(b) * deep(b), 0), up: g.y - lot.y, kind: g.kind };
  }).filter((p) => p.boxes.length);
}

/** Its stairs, each tread counted from the lowest of its flight. A tread is what one steps on between something lower and something higher. */
function flights(all: Piece[], floor: number): { treads: Piece[]; list: Flight[]; stairs: { flight: Flight; kind: Floor }[] } {
  const steps = (a: Piece, b: Piece) => { const d = b.up - a.up; return Math.abs(d) > RISE[0] && Math.abs(d) < RISE[1] && meet(a, b) ? Math.sign(d) : 0; };
  const treads = all.filter((p) => p.area < TREAD && Math.min(wide(p.all), deep(p.all)) > WALL && [1, -1].every((way) => all.some((q) => q !== p && steps(p, q) === way)));
  const runs = groups(treads, (a, b) => steps(a, b) !== 0).map((one) => one.sort((a, b) => a.up - b.up)), told = (one: Piece[]) => one.map((t) => ({ box: t.all, up: t.up - floor }));
  // A step or two in a doorway belong to the room; more of them are stairs, which stand between two.
  const long = runs.filter((one) => one.length > 2);
  return { treads: long.flat(), list: runs.map(told), stairs: long.map((one) => ({ flight: told(one), kind: one[0].kind as Floor })) };
}

/** A house one can walk into, read off its floors: where the door is, which rooms there are and how one gets from one to the next, its stairs and the floor they lead to. Nothing if there is no way in. */
export function survey(lot: Lot, circuit: number, ground: Ground[]): House | undefined {
  const every = pieces(lot, circuit, ground), own = every.filter((p) => p.kind !== 'snow'), first = own.filter((p) => p.all[1] < 0.3), near = new Set(first);
  for (const p of near) for (const q of own) if (!near.has(q) && meet(p, q)) near.add(q);
  // A shed or a slab in the garden has a floor too, and is no room of the house.
  const ends = Math.max(...[...near].map((p) => p.all[3])), all = own.filter((p) => near.has(p) || p.all[1] < ends), leads = (p: Piece) => p.all[1] < 0.05 && p.all[3] < 0.3 && wide(p.all) < 2.5;
  // Where a door has stood open for weeks a drift lies in it, higher than the floor behind; what lies before it is the porch.
  const drift = every.find((p) => p.kind === 'snow' && leads(p) && p.all[1] > -0.05), sill = all.find(leads) ?? drift, inner = sill && sill === drift ? all.find((p) => meet(p, sill)) : sill;
  if (!sill || !inner) return undefined;
  const floor = inner.up, { treads, list, stairs } = flights(all, floor), thin = all.filter((p) => !treads.includes(p) && Math.min(wide(p.all), deep(p.all)) < WALL && p !== sill);
  const flats = all.filter((p) => p !== sill && !treads.includes(p) && !thin.includes(p));
  const high = flats.filter((p) => p.up - floor > 1.9), above = high.length ? high.reduce((a, b) => (b.area > a.area ? b : a)).up - floor : undefined;
  const isUpper = (p: Piece) => p.up - floor > 1.9;
  const rooms: Record<string, Room> = {}, whose = new Map<Piece, string>(), ways: Way[] = [];
  stairs.forEach(({ flight, kind }, i) => { rooms[`stairs ${i + 1}`] = { box: flight.map((t) => t.box), floor: kind, live: 0.4 }; });
  groups(flats, (a, b) => isUpper(a) === isUpper(b) && !!meet(a, b)).forEach((one, i) => {
    const area = one.reduce((sum, p) => sum + p.area, 0), floorOf = one.reduce((a, b) => (b.area > a.area ? b : a)).kind as Floor, name = `room ${i + 1}`;
    for (const p of one) whose.set(p, name);
    rooms[name] = { box: one.flatMap((p) => p.boxes), floor: floorOf, live: LIVE[floorOf](area), ...(isUpper(one[0]) ? { upper: true } : {}) };
  });
  for (const t of thin) {
    const [l, f, r, k] = t.all, across = wide(t.all) > deep(t.all), x = (l + r) / 2, y = (f + k) / 2, long = across ? r - l : k - f;
    const at = (dx: number, dy: number) => flats.find((p) => isUpper(p) === isUpper(t) && p.boxes.some((b) => holds(b, x + dx, y + dy))), out = Math.min(r - l, k - f) / 2 + 0.06;
    // A step or two may lie in the doorway, before the room does.
    const on = (sign: number) => [0, 0.25, 0.5, 0.75].map((more) => (across ? at(0, sign * (out + more)) : at(sign * (out + more), 0))).find((p) => p), one = on(-1), two = on(1), a = one && whose.get(one), b = two && whose.get(two);
    if (a && b && a !== b) ways.push({ a: across ? [l, y] : [x, f], b: across ? [r, y] : [x, k], joins: [a, b], costs: long > 1.25 ? 0.5 : 0.8 });
  }
  stairs.forEach(({ flight: one }, i) => {
    // Below one walks onto them; at their head the ceiling has closed in.
    for (const [t, costs] of [[one[0], 0], [one[one.length - 1], 0.35]] as const) for (const p of flats) {
      const s = p.boxes.map((b) => seam(b, t.box)).find((v) => v), d = p.up - floor - t.up;
      if (s && Math.abs(d) < RISE[1] && (costs ? d > 0 : d < 0)) { ways.push({ a: s[0], b: s[1], joins: [whose.get(p)!, `stairs ${i + 1}`], costs }); break; }
    }
  });
  const edge = (k: number, g: (...v: number[]) => number) => g(...flats.map((p) => p.all[k]));
  // What leads out at the other end, into the garden.
  const last = Math.max(...flats.filter((p) => p.area > 1).map((p) => p.all[3])), backs = all.filter((p) => !isUpper(p) && deep(p.all) < 0.3 && wide(p.all) > 0.6 && wide(p.all) < 1.4 && p.all[1] > last - 0.05).map((p) => [(p.all[0] + p.all[2]) / 2, p.all[3]] as const);
  return {
    backs,
    extent: [edge(0, Math.min) - 0.18, 0, edge(2, Math.max) + 0.18, edge(3, Math.max) + 0.18], floor, door: [(sill.all[0] + sill.all[2]) / 2, 0], rooms, ways, flights: list,
    ...(above ? { above, attic: { hz: 300, loud: -10 } } : {}), shell: { hz: 245, loud: -12 },
    soft: { long: 0.33, fades: 0.058, open: 0.55, first: [[0.0059, 0.5], [0.0092, -0.37], [0.0139, 0.31], [0.0207, 0.21]], room: -11, boots: -7.5 },
    hard: { long: 0.41, fades: 0.105, open: 0.89, first: [[0.0038, 0.55], [0.0058, -0.44], [0.0084, 0.39], [0.0126, 0.31]], room: -13, boots: -9.5 },
    tread: { loud: -1.5, rate: 0.95 }, boards: loose(rooms, ways),
    called: { hum: 'fridge', furnace: 'duct' }, has: [['draft', (sill.all[0] + sill.all[2]) / 2, 0.1, 0.17]],
  };
}

/** Boards that give: where everybody treads, before the doors, and somewhere in the middle of a wooden room. Not every one, and always the same. */
function loose(rooms: Record<string, Room>, ways: Way[]): Board[] {
  const out: Board[] = [], add = (x: number, y: number, reach: [number, number], name: string) => {
    if (quirk(x, y, 1) > 0.62) return;
    out.push({ at: [x, y], reach, voice: 3 + Math.floor(3 * quirk(x, y, 2)), rate: 0.74 + 0.32 * quirk(x, y, 3), loud: -14 + 4.5 * quirk(x, y, 4), ...(rooms[name].upper ? { upper: true } : {}) });
  };
  for (const { a, b, joins } of ways) for (const name of joins) {
    const { floor, box } = rooms[name], x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2, across = Math.abs(b[0] - a[0]) > Math.abs(b[1] - a[1]);
    if (floor !== 'wood' || name.startsWith('stairs')) continue;
    const side = [1, -1].find((s) => box.some((q) => holds(q, x + (across ? 0 : s * 0.4), y + (across ? s * 0.4 : 0))));
    if (side) add(x + (across ? 0 : side * 0.45), y + (across ? side * 0.45 : 0), across ? [0.45, 0.24] : [0.24, 0.45], name);
  }
  for (const [name, { floor, box }] of Object.entries(rooms)) if (floor === 'wood' && !name.startsWith('stairs')) { const b = box.reduce((p, q) => (wide(q) * deep(q) > wide(p) * deep(p) ? q : p)); add(b[0] + wide(b) * (0.35 + 0.3 * quirk(b[0], b[1], 5)), b[1] + deep(b) * (0.35 + 0.3 * quirk(b[0], b[1], 6)), [0.36, 0.34], name); }
  return out;
}

/** Gives the treads their voices: those that are written down for that house, or else about every fourth creaks, by where it lies. */
function voiced(all: Flight[] | undefined, boards: Board[] = []): Flight[] | undefined {
  return all?.map((flight) => {
    const said = flight.map(({ box }) => boards.find((b) => !b.upper && holds(box, b.at[0], b.at[1]))), any = said.some((b) => b);
    let last = -9;
    return flight.map((t, i) => {
      const x = (t.box[0] + t.box[2]) / 2, y = (t.box[1] + t.box[3]) / 2, own = !any && flight.length > 2 && quirk(x, y, 7) < 0.27 && i - last > 2;
      if (own) last = i;
      return { ...t, board: said[i] ?? (own ? { at: [x, y], reach: [1, 1], voice: 1 + Math.floor(2 * quirk(x, y, 8)), rate: 0.74 + 0.24 * quirk(x, y, 9), loud: -9 + 2.5 * quirk(x, y, 10) } : undefined) };
    });
  });
}

/** Every house one can walk into, by name: as it is written down in open.ts, or else as its floors tell it with what LIKE has to add. Without a list from the page, those that are written down. */
export function known(lots: Lot[], open?: string[], ground: Ground[] = []): Map<string, House> {
  // Through whatever stands open at the back it draws as it does at the front.
  const drafts = (h: House | undefined): House['has'] => (h?.backs ?? []).map(([r, b]) => ['draft', r, b - 0.15, 0.17] as const);
  return new Map(lots.flatMap((lot, i): [string, House][] => {
    const own = HOUSES[lot.name];
    if (open ? !open.includes(lot.name) : !own) return [];
    const read = survey(lot, i + 1, ground), { empty = 0, shut, live = [], ...like } = LIKE[lot.name] ?? {};
    if (own) return [[lot.name, { ...own, backs: read?.backs, has: [...own.has, ...drafts(read)], flights: voiced(read?.flights, own.boards) }]];
    if (!read) { console.warn(`Nobody can tell the ear how ${lot.name} is laid out: no floor leads in at its front door.`); return []; }
    if (empty) for (const r of Object.values(read.rooms)) r.live = Math.min(1, r.live + empty);
    const plan = new Rooms(read);
    for (const [r, b, much] of live) read.rooms[plan.at(r, b)].live = much;
    if (shut) for (const w of read.ways ?? []) if (Math.hypot((w.a[0] + w.b[0]) / 2 - shut.at[0], (w.a[1] + w.b[1]) / 2 - shut.at[1]) < 0.5) { w.opens = { by: shut.by, costs: 0.7 }; w.costs = 3; }
    return [[lot.name, { ...read, ...like, flights: voiced(read.flights, like.boards), called: { ...read.called, ...like.called }, has: [...read.has, ...drafts(read), ...(like.has ?? [])], not: like.not }]];
  }));
}
