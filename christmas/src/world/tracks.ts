import { seeded } from '../core/random';
import { CELLS } from './boots';
import { D, W, mod, way } from './layout';

/** A shovel's stroke is no picture on the sheet of prints: the shader draws it. */
export const SPADE = 8;
/** Nor is this: a breath of grey round feet so small that the ground's first coarse look would take the snow for untouched and never draw them (`trodden` in ground.ts). Nobody sees it. */
export const HINT = 9;
const hint = (x: number, z: number): Stamp => ({ x, z, heading: 0, size: 1.8, mirror: 1, cell: HINT, fill: 0, depth: 0, wide: 0.95 });

/** base: how deep the snow had been cleared before the foot came down on it. heading: which way it points, as the walker's yaw. mirror: -1 for a left foot. fill: how far it has snowed in, 0 to 1. wide: how much wider than long it is stretched. */
export interface Stamp { x: number; z: number; heading: number; size: number; mirror: number; cell: number; fill: number; depth: number; wide?: number; born?: number; base?: number }

interface Place { road: { line: [number, number][]; half: number }; trails: [number, number][][]; cleared?: number[][]; prints?: { way: [number, number][]; size: number; ends: string }[]; lots: { name: string; x: number; y: number; z: number; yaw: number; drive: number }[]; pond: { x: number; z: number; a: number; b: number }; things: { asset: string; x: number; z: number; yaw: number; lot?: string }[] }
/** Cars somebody has got out of tonight: their snow is thin and their windscreens are swept. The others have stood. */
const DRIVEN = new Set(['van', 'sedan_new']);

/** Walks and drives that somebody has shovelled: one stamp a stroke, and the clods beside them. tools/walks.py lays them out. */
export function shovelled(world: Place): Stamp[] {
  const rand = seeded(4);
  return (world.cleared ?? []).map(([x, z, heading, w, l, depth, fill, cell]) => { const size = l / 0.42; return { x, z, heading, size, mirror: rand() < 0.5 ? 1 : -1, cell, fill, depth, wide: w / 0.22 / size - 1 }; });
}
/** How deep it has been cleared at a spot. Later strokes lie on earlier ones. */
export function clearedAt(strokes: Stamp[], x: number, z: number): number {
  for (let i = strokes.length - 1; i >= 0; i--) {
    const s = strokes[i];
    if (s.cell !== SPADE) continue;
    const dx = way(s.x, x, W), dz = way(s.z, z, D), c = Math.cos(s.heading), t = Math.sin(s.heading);
    if (Math.abs(dx * c - dz * t) < 0.11 * s.size * (1 + (s.wide ?? 0)) && Math.abs(dx * t + dz * c) < 0.21 * s.size) return s.depth;
  }
  return 0;
}

/** Everyone and everything that went before you tonight. Each line of prints means something; nobody who made one is to be seen. */
export function earlier(world: Place): Stamp[] {
  const rand = seeded(1224), out: Stamp[] = [], normal = () => (rand() + rand() + rand() + rand() - 2) * 1.73;
  const boot = (small = 1) => ({ cell: 2 + Math.floor(rand() * 3), size: small * (0.94 + rand() * 0.14), toes: 0.06 + rand() * 0.14, stance: 0.07 + rand() * 0.04 });

  /** Walks along the points, one foot after the other. `deep` in metres. */
  const walk = (points: [number, number][], deep: number, fill: number, shoe = boot(), pace = 0.68, until = 1) => {
    const run = [0];
    for (let i = 1; i < points.length; i++) run.push(run[i - 1] + Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]));
    const long = run[run.length - 1] * until, k = pace * shoe.size, a = rand() * 6, b = rand() * 6;
    for (let s = 0, n = 0; s < long; s += k * (0.94 + 0.12 * rand()), n++) {
      let i = 1;
      while (i < run.length - 1 && run[i] < s) i++;
      const t = (s - run[i - 1]) / Math.max(1e-6, run[i] - run[i - 1]), dx = points[i][0] - points[i - 1][0], dz = points[i][1] - points[i - 1][1], heading = Math.atan2(-dx, -dz), left = n % 2 === 0;
      const sway = 0.12 * Math.sin(s * 0.23 + a) + 0.05 * Math.sin(s * 0.7 + b), side = (left ? -shoe.stance : shoe.stance) + sway + normal() * 0.012;
      out.push({ x: points[i - 1][0] + dx * t + Math.cos(heading) * side, z: points[i - 1][1] + dz * t - Math.sin(heading) * side, heading: heading + (left ? shoe.toes : -shoe.toes) + normal() * 0.05, size: shoe.size * (1 + deep) * (0.92 + 0.2 * rand()), mirror: left ? -1 : 1, cell: shoe.cell, wide: 0.35 * rand() * Math.min(1, deep / 0.08),
        fill: Math.min(0.92, Math.max(0, fill + (0.06 + deep) * normal())), depth: deep * (0.7 + 0.5 * rand()) });
      if (deep > 0.06) out.push({ x: points[i - 1][0] + dx * t + Math.cos(heading) * side - Math.sin(heading) * 0.12, z: points[i - 1][1] + dz * t - Math.sin(heading) * side - Math.cos(heading) * 0.12, heading, size: (0.55 + 0.5 * rand()) * shoe.size, mirror: rand() < 0.5 ? 1 : -1, cell: CELLS.scuff, fill, depth: deep * (0.25 + 0.3 * rand()) });
      if (deep > 0.06 && rand() < 0.6) out.push({ x: points[i - 1][0] + dx * t + Math.cos(heading) * (side + normal() * 0.12) - Math.sin(heading) * 0.2, z: points[i - 1][1] + dz * t - Math.sin(heading) * side - Math.cos(heading) * 0.2, heading: rand() * 6.3, size: 0.5 + 0.5 * rand(), mirror: 1, cell: CELLS.scuff, fill: fill * 0.8, depth: 0.02 });
    }
  };
  /** A pair of tyres along the points, about 1.45 m apart. */
  const drive = (points: [number, number][], fill: number, depth: number, closed = false) => {
    for (let i = 0; i < points.length - (closed ? 0 : 1); i++) {
      const [x0, z0] = points[i], [x1, z1] = points[(i + 1) % points.length], long = Math.hypot(x1 - x0, z1 - z0), heading = Math.atan2(-(x1 - x0), -(z1 - z0));
      for (let s = 0; s < long; s += 0.2) for (const side of [-0.73, 0.73]) {
        const x = x0 + ((x1 - x0) * s) / long, z = z0 + ((z1 - z0) * s) / long;
        // Never quite in the same rut, now deeper and now drifted over.
        const off = side + 0.022 * Math.sin((i * 4 + s) * 1.3 + side) + 0.015 * normal(), snowed = 0.16 * Math.sin((i * 4 + s) * 0.31 + side * 2) + 0.1 * Math.sin((i * 4 + s) * 1.7);
        out.push({ x: x + Math.cos(heading) * off, z: z - Math.sin(heading) * off, heading: heading + 0.02 * normal(), size: 1, mirror: rand() < 0.5 ? 1 : -1, cell: CELLS.tyre, fill: Math.min(0.93, Math.max(0, fill + snowed)), depth, wide: 0.1 * rand() });
        // What the tyre threw out lies beside it.
        if (rand() < 0.16) { const by = off + (rand() < 0.5 ? -0.14 : 0.14); out.push({ x: x + Math.cos(heading) * by, z: z - Math.sin(heading) * by, heading: heading + normal() * 0.3, size: 0.55 + 0.6 * rand(), mirror: rand() < 0.5 ? 1 : -1, cell: CELLS.clods, fill: Math.min(0.85, fill + 0.15 * rand()), depth: 0.03 }); }
      }
    }
  };
  const { line } = world.road, n = line.length;
  /** The road's middle moved to its right by `off`, from one point of it to another. */
  const lane = (off: number, from = 0, many = n): [number, number][] => Array.from({ length: many }, (_, i) => {
    const [x, z] = line[mod(from + i, n)], [a, b] = line[mod(from + i + 1, n)], [c, d] = line[mod(from + i - 1, n)], l = Math.hypot(a - c, b - d), wander = off + 0.25 * Math.sin(i * 0.23) + 0.12 * Math.sin(i * 0.61 + off);
    return [x + (-(b - d) / l) * wander, z + ((a - c) / l) * wander];
  });
  // Cars came home hours ago, in the two ruts everyone keeps to, and one or two since.
  drive(lane(1.7), 0.34, 0.055, true); drive(lane(-1.65), 0.42, 0.055, true); drive(lane(1.42), 0.8, 0.045, true); drive(lane(-1.3), 0.82, 0.045, true);
  drive(lane(1.55), 0.45, 0.034, true); drive(lane(-1.75, 40, 70), 0.55, 0.034);
  // What the plough broke up and threw aside, along both edges, in heaps; and strays in the road.
  const { half } = world.road;
  for (const side of [-1, 1]) lane(0).forEach(([x, z], i, all) => {
    const [a, b] = all[(i + 1) % n], long = Math.hypot(a - x, b - z), dx = (a - x) / long, dz = (b - z) / long;
    for (let k = 0; k < long * 5; k++) {
      const s = rand() * long, off = side * (half + 0.5 + normal() * 0.33), thick = 0.5 + 0.5 * Math.sin((i * long + s) * 0.7 + side) * Math.sin((i * long + s) * 0.23);
      if (rand() > 0.35 + 0.65 * thick) continue;
      out.push({ x: x + dx * s - dz * off, z: z + dz * s + dx * off, heading: rand() * 6.3, size: 1 + 1.6 * rand(), mirror: rand() < 0.5 ? 1 : -1, cell: CELLS.clods, fill: 0.15 + 0.5 * rand(), depth: 0.035 + 0.07 * rand(), wide: 0.8 * rand() });
    }
    for (let k = 0; k < 2; k++) { const s = rand() * long, off = side * half * Math.sqrt(rand()); out.push({ x: x + dx * s - dz * off, z: z + dz * s + dx * off, heading: rand() * 6.3, size: 0.6 + 0.5 * rand(), mirror: 1, cell: CELLS.clods, fill: 0.45 + 0.4 * rand(), depth: 0.035, wide: 0.6 }); }
  });
  // Someone has walked a dog round the block, on the road.
  walk([...lane(2.9), lane(2.9)[0]], 0.03, 0.62);

  const lot = (name: string) => world.lots.find((l) => l.name === name)!;
  /** From a lot's own metres (x as seen in the plan, z toward the street) to the world's. */
  const at = (name: string, x: number, z: number): [number, number] => { const l = lot(name), c = Math.cos(l.yaw), s = Math.sin(l.yaw); return [l.x + x * c + z * s, l.z - x * s + z * c]; };
  for (const l of world.lots) {
    if (l.name === 'dark') continue;
    // Into the drive and out of it, and from the car to the door.
    drive([at(l.name, l.drive, 4), at(l.name, l.drive, 11), at(l.name, l.drive + 0.3, 13)], 0.45 + 0.3 * rand(), 0.04);
    walk([at(l.name, l.drive, 3.5), at(l.name, l.drive * 0.5, 2.1), at(l.name, 0.2, 1.9)], 0.035, 0.4 + 0.3 * rand());
    if (rand() < 0.6) walk([at(l.name, 0.1, 1.9), at(l.name, l.drive * 0.6, 2.2), at(l.name, l.drive + 1.4, 6), at(l.name, l.drive + 1.8, 10.6)], 0.05, 0.3 + 0.4 * rand());
  }
  // Out at the driver's door: both feet down facing away from the car, then along it and up to the house. Some came home hours ago.
  for (const car of world.things) {
    if (!DRIVEN.has(car.asset) || !car.lot) continue;
    const c = Math.cos(car.yaw), s = Math.sin(car.yaw), by = (x: number, z: number): [number, number] => [car.x + x * c + z * s, car.z - x * s + z * c];
    const door = at(car.lot, 0.2, 1.9), far = (p: [number, number]) => Math.hypot(p[0] - door[0], p[1] - door[1]), end = far(by(1.4, 2.9)) < far(by(1.4, -2.9)) ? 2.9 : -2.9, old = 0.05 + 0.3 * rand(), shoe = boot();
    for (const k of [-1, 1]) { const [x, z] = by(1.22 + 0.05 * rand(), 0.6 + k * 0.13); out.push({ x, z, heading: car.yaw - Math.PI / 2 + k * 0.12, size: shoe.size, mirror: k, cell: shoe.cell, fill: old, depth: 0.085 }); }
    walk([by(1.4, 0.6 + Math.sign(end) * 0.4), by(1.45, end), door], 0.075, old, shoe);
  }
  // Children: all over their own lawn, round the fort, and to and from the angels.
  for (let k = 0; k < 15; k++) {
    const small = boot(0.68 + 0.12 * rand()), p: [number, number][] = [];
    let x = -3 + 9 * rand(), z = 3 + 6 * rand(), a = rand() * 6.3;
    for (let i = 0; i < 7; i++) { p.push(at('kids', x, z)); a += normal() * 0.8; x = Math.min(8, Math.max(-4, x + Math.sin(a) * 1.7)); z = Math.min(10.5, Math.max(2.4, z + Math.cos(a) * 1.7)); }
    walk(p, 0.11, 0.25 + 0.4 * rand(), small, 0.5);
  }
  // Two angels, a big one and a small one, side by side, looking up. Pressed into the snow by arms and legs going back and forth.
  const angel = (x: number, z: number, turn: number, big: number) => {
    const c = Math.cos(turn), s = Math.sin(turn), dent = (u: number, v: number, a: number, size: number, depth: number, wide = 0) => { const [px, pz] = at('kids', x + (u * c + v * s) * big, z + (-u * s + v * c) * big), l = lot('kids'); out.push({ x: px, z: pz, heading: l.yaw + turn + a, size: size * big, mirror: rand() < 0.5 ? 1 : -1, cell: CELLS.patch, fill: 0.1, depth: depth * (0.9 + 0.2 * rand()), wide }); };
    for (let k = 0; k < 3; k++) { dent(0, -0.62, 0.3 * k, 0.75, 0.075, 0.5); dent(0.03 * normal(), -0.3 + 0.02 * k, 0, 1.15, 0.085, 0.5); dent(0.03 * normal(), 0.05, 0.1, 1.15, 0.09, 0.5); }
    for (const side of [-1, 1]) {
      for (let a = 0.35; a < 1.95; a += 0.06) for (let r = 0.24; r < 0.72; r += 0.13) dent(side * Math.sin(a) * r, -0.36 + Math.cos(a) * r, -side * a, 0.72, 0.066 - 0.02 * r);
      for (let a = 0.05; a < 0.62; a += 0.05) for (let r = 0.2; r < 0.86; r += 0.14) dent(side * Math.sin(a) * r, 0.12 + Math.cos(a) * r, -side * a, 0.72, 0.066 - 0.015 * r);
    }
  };
  angel(-0.8, 8.4, 0.2, 1.05); angel(1.0, 8.9, 0.05, 0.8);
  // The rink's rim: what was shovelled off it, all round.
  const { pond } = world;
  for (let a = 0; a < 2 * Math.PI; a += 0.012) {
    const w = (1 + 0.09 * Math.sin(3 * a + 0.6) + 0.05 * Math.sin(5 * a)) * (1.07 + 0.045 * normal());
    out.push({ x: pond.x + Math.cos(a) * pond.a * w, z: pond.z + Math.sin(a) * pond.b * w, heading: rand() * 6.3, size: 0.9 + 1.4 * rand(), mirror: rand() < 0.5 ? 1 : -1, cell: CELLS.clods, fill: 0.2 + 0.4 * rand(), depth: 0.035 + 0.07 * rand(), wide: 0.7 * rand() });
  }
  // The one who was putting up lights: door, box, ladder, box, ladder; and no prints leading away.
  walk([at('ladder', 0.2, 1.9), at('ladder', -1.6, 2.3), at('ladder', -2.5, 1.9)], 0.1, 0.1);
  walk([at('ladder', -2.5, 1.7), at('ladder', -3.3, 1.5), at('ladder', -3.6, 1.05)], 0.1, 0.08);
  walk([at('ladder', -3.5, 1.2), at('ladder', -2.8, 2.0)], 0.1, 0.06);
  // Someone came down the couple's walk, looked at the street, and went in again.
  walk([at('couple', 0.2, 2), at('couple', 0.4, 10.6), at('couple', 0.9, 10.9)], 0.09, 0.35); walk([at('couple', 1.0, 10.6), at('couple', 0.9, 6), at('couple', 0.5, 2)], 0.09, 0.33);
  // Nobody builds a snowman and leaves the lawn untouched: from the steps to it, round and round it, and home. Hours ago, so half snowed in; the balls were rolled up over there, and left lanes.
  const builders = (house: string, x: number, z: number, door: number, many: number) => {
    for (let k = 0; k < many; k++) {
      const small = boot(0.62 + 0.1 * k), turns = 1.6 + rand(), start = rand() * 6.3, round = Array.from({ length: 11 }, (_, i) => { const q = start + (i / 10) * turns * 6.3, r = 0.95 + 0.22 * k + 0.16 * Math.sin(i * 1.9 + k); return at(house, x + r * Math.cos(q), z + r * Math.sin(q)); });
      walk([at(house, door + 0.3 * k, 2.2), at(house, (door + x) / 2 + normal() * 0.4, z * 0.62 + 0.5), ...round, at(house, (door + x) / 2 + 0.6 + normal() * 0.4, z * 0.55 + 0.6), at(house, door - 0.2 * k, 2.4)], 0.12, 0.42 + 0.2 * rand(), small);
    }
  };
  builders('show', -4.6, 8.0, 0.4, 3); builders('den', -5.2, 6.8, 0.6, 1);
  // The park: in from the south to the tree and round it, over to the pond, up through the gap to the sled hill.
  const shoes = [boot(), boot(0.95), boot(0.75), boot(0.7)];
  shoes.forEach((s, i) => walk([[2 + i * 0.6, 33], [3 + i * 0.5, 24], [5 + i * 0.3, 15 + i * 0.3], [9 + i * 0.2, 13.8 + i * 0.3], [13.8 + 0.2 * i, 8.5], [10, 2.6 - 0.3 * i], [3.5 - 0.2 * i, 4.5], [-1.8, 9 + i * 0.4], [-3.4, 12]], 0.1, 0.42 + 0.05 * i, s, 0.62));
  for (let k = 0; k < 7; k++) walk([[-4.4 + normal() * 0.5, 1], [-4.5 + normal() * 0.3, -8.5], [-2 + normal(), -15], [4 + normal(), -13.5], [9 + normal() * 0.6, -9.2]], 0.1, 0.3 + 0.4 * rand(), boot(0.7 + 0.3 * rand()), 0.58);
  // One line out of the trees behind the blue house, across the road and to the swings, where it ends.
  walk([at('blue', -6, -34), at('blue', -8, -22), at('blue', -9.5, -12), at('blue', -9.5, -4), at('blue', -9.5, 9), [-50, 2], [-46, -8], [-30, -19], [-8, -21], [10, -21.5], [20.4, -19.7]], 0.09, 0.18, boot(0.9), 0.66);
  // And one that stops in the middle of a lawn: two feet side by side.
  const stop: [number, number][] = [at('grandmother', 5.5, 10.8), at('grandmother', 4.2, 9), at('grandmother', 4.0, 7.2)];
  walk(stop, 0.1, 0.12, boot(0.8), 0.55);
  // A doe comes down to the gardens when the lights are out: out of the wood, to what there is to eat, and back in by another way. Two slender halves to each foot (src/world/eyes.ts has her own two).
  const doe = (house: string, way_: [number, number][], fill: number) => {
    const p = way_.map(([x, z]) => at(house, x, z)), a = rand() * 6; let step = 0;
    for (let i = 1, s = 0; i < p.length; i++) {
      const [ax, az] = p[i - 1], [bx, bz] = p[i], long = Math.hypot(bx - ax, bz - az), dx = (bx - ax) / long, dz = (bz - az) / long, heading = Math.atan2(-dx, -dz);
      for (; s < long; s += 0.46 + 0.1 * rand()) {
        const off = (++step & 1 ? 0.055 : -0.055) + 0.14 * Math.sin(s * 0.9 + a + i), x = ax + dx * s - dz * off, z = az + dz * s + dx * off, h = heading + normal() * 0.1, depth = 0.08 + 0.02 * rand();
        out.push(hint(x, z));
        for (const k of [-1, 1]) out.push({ x: x + Math.cos(h) * 0.017 * k, z: z - Math.sin(h) * 0.017 * k, heading: h + 0.13 * k, size: 0.25, mirror: k, cell: 4, fill, depth });
      }
      s -= long;
    }
  };
  doe('candles', [[9, -40], [7.5, -30], [5, -24], [3.5, -19], [2.6, -17.6], [3.8, -17], [5.5, -20], [10, -27], [13, -38]], 0.22);
  doe('grandmother', [[-12, -38], [-9.5, -28], [-8, -20], [-6.4, -13.4], [-7.4, -12.6], [-10.5, -17], [-13, -26], [-17, -37]], 0.3);
  doe('dark', [[-8, -40], [-5, -28], [-2, -17], [1.5, -12.5], [5, -13.5], [8, -20], [9, -30], [12, -40]], 0.12);
  // The lost cat: from under the notice with its picture, through the park and the gap in the ridge, to a back step where somebody has put out two dishes. One foot in the hole of the other, as cats go.
  const paws: [number, number][] = [[3.2, 38.4], [2.2, 35.5], [0.6, 31], [-1.8, 24], [-0.2, 17.5], [-0.4, 13.2], [0.8, 8], [-2, 1], [-4.2, -7], [-5, -16], [-3.6, -25], [-1.2, -33], at('grandmother', 7.4, 11), at('grandmother', 8.1, 4), at('grandmother', 8.3, -6), at('grandmother', 6.2, -10.4), at('grandmother', 2.4, -10), at('grandmother', 0.5, -9.1)];
  for (let i = 1, s = 0; i < paws.length; i++) {
    const [ax, az] = paws[i - 1], [bx, bz] = paws[i], long = Math.hypot(bx - ax, bz - az), dx = (bx - ax) / long, dz = (bz - az) / long, heading = Math.atan2(-dx, -dz);
    for (; s < long; s += 0.24 + 0.07 * rand()) {
      const off = 0.35 * Math.sin((s / long) * Math.PI) * Math.sin(i * 2.4) + 0.05 * Math.sin(s * 1.9) + normal() * 0.012;
      out.push(hint(ax + dx * s - dz * off, az + dz * s + dx * off));
      out.push({ x: ax + dx * s - dz * off, z: az + dz * s + dx * off, heading: heading + normal() * 0.15, size: 0.19 + 0.02 * rand(), mirror: rand() < 0.5 ? 1 : -1, cell: 4, fill: 0.12 + 0.2 * rand(), depth: 0.05 + 0.015 * rand(), wide: 0.45 });
    }
    s -= long;
  }
  // Behind the houses, all of it tonight: tools/backs/*.json. Whoever stopped to do something stood there with both feet side by side.
  for (const w of world.prints ?? []) {
    const shoe = boot(w.size), fill = 0.08 + 0.12 * rand();
    walk(w.way, 0.09, fill, shoe, 0.62);
    if (w.ends === 'stands') { const [[a, b], [x, z]] = w.way.slice(-2), h = Math.atan2(-(x - a), -(z - b)); for (const k of [-1, 1]) out.push({ x: x + Math.cos(h) * 0.1 * k * w.size, z: z - Math.sin(h) * 0.1 * k * w.size, heading: h - 0.12 * k, size: shoe.size, mirror: k, cell: shoe.cell, fill, depth: 0.095 }); }
  }
  // Twenty to a party, from the cars along the road and from the drive, all to one door and none away from it.
  for (let k = 0; k < 20; k++) {
    const u = -1 + 2 * rand(), v = normal() * 0.3, shoe = boot(0.82 + 0.25 * rand()), fill = 0.12 + 0.5 * rand();
    walk(k % 3 ? [at('party', 5 * u, 12.6), at('party', 0.8 * u + v, 10.4), at('party', 0.2 + v, 6), at('party', 0.05 + 0.8 * v, 2.1)] : [at('party', -5.6, 3.6 + 2 * rand()), at('party', -3.5, 3.4 + v), at('party', -1.1, 3.2 + v), at('party', 0.6 * v, 2.1)], 0.07, fill, shoe, 0.6);
  }
  // To the dark house somebody came tonight and went again: in by himself, out with short wide steps, his arms full.
  walk([at('dark', -1.9, 12.2), at('dark', -1.5, 9.2), at('dark', -0.5, 4.6), at('dark', 0.05, 1.8)], 0.1, 0.42, { ...boot(), stance: 0.08 }, 0.66);
  walk([at('dark', -0.15, 1.8), at('dark', 0.2, 4.4), at('dark', 1.6, 9.2), at('dark', 2.9, 12.2)], 0.11, 0.3, { ...boot(), stance: 0.13, toes: 0.26 }, 0.5);
  // Nobody has cleared the den's: a pizza, a paper, a child fetched and brought.
  for (let k = 0; k < 4; k++) walk([at('den', 2.2, 3.4 + 0.5 * rand()), at('den', 1.2, 2.7 + 0.2 * normal()), at('den', 0.1, 1.7)], 0.08, 0.2 + 0.4 * rand(), boot(k === 3 ? 0.72 : 1), 0.6);
  // A way through the woods, gone over by one other person, some time ago.
  (world.trails ?? []).forEach((t, i) => walk(t, 0.12, 0.2 + 0.1 * i));
  return out;
}
