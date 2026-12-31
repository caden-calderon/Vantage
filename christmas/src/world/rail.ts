import type { Vector3 } from 'three/webgpu';
import type { Lot } from './data';
import { D, W, way } from './layout';

/** The signalman's line: two closed runs that share their first metres, in his house's own axes (x right, up, z out of the front; not yet turned). `out`: where the garden's run leaves the house, metres along it. */
export interface Rails { lot: number; track: [number, number, number][]; garden: [number, number, number][]; out: number }
/** One car, by its asset's name, and metres from its middle to its couplings. */
const CARS: [string, number, number][] = [['engineer_engine', 0.06, 0.0785], ['engineer_tender', 0.036, 0.036], ['engineer_boxcar', 0.074, 0.074], ['engineer_gondola', 0.074, 0.074], ['engineer_caboose', 0.058, 0.058]];
const GAP = 0.009;
/** What rides in the open wagon, by its asset: from the deed that sends it to the one by which it has arrived (tools/engineer/endeeds.py). `meets`: for the room one steps into as one sends it, the hole in the wall the engine then comes out of: which wall, where, and for the how manieth time on its way round. */
export const LOADS: { asset: string; sent: string; got: string; from: Room; meets: Partial<Record<Room, [0 | 1, number, number]>> }[] = [
  { asset: 'engineer_star', sent: 'engineer/snack', got: 'engineer/star found', from: 'kitchen', meets: { living: [1, 5.25, 1], hall: [0, 1.3, 1] } },
  { asset: 'engineer_packet', sent: 'engineer/packet sent', got: 'engineer/packet found', from: 'bench', meets: { hall: [0, -1.1, 0], living: [0, 1.3, 0] } },
];
export const WAGON = 3;
type Room = 'bench' | 'hall' | 'living' | 'kitchen';
const roomOf = (x: number, y: number): Room => (x < -1.1 ? 'bench' : y > 6.2 || (y > 5.25 && x > 1.3) ? 'kitchen' : x < 1.3 ? 'hall' : 'living');
/** The walls between them and those to the outside, each with the opening one sees through: axis across it, where, from and to along it, the opening. */
const WALLS: [0 | 1, number, number, number, number, number][] = [[0, -1.1, 0, 6.1, 2.05, 2.85], [0, 1.3, 0, 6.2, 0.55, 2.15], [1, 5.25, 1.3, 8.5, 1.6, 2.5], [1, 6.2, -4, 1.3, 0.15, 1.05],
  [1, 8.1, -3.9, 8.6, 1.745, 2.655], [1, 0.1, -3.9, 8.6, -0.455, 0.455], [0, -3.8, 0, 8.2, 0, 0], [0, 8.5, 0, 8.2, 0, 0]];
/** Whether nothing of the house stands between two spots of the plan. */
function clear(a: [number, number], b: [number, number]): boolean {
  return WALLS.every(([k, at, lo, hi, p, q]) => { if (a[k] > at === b[k] > at) return true; const t = (at - a[k]) / (b[k] - a[k]), c = a[1 - k] + t * (b[1 - k] - a[1 - k]); return c < lo || c > hi || (c > p && c < q); });
}
/** Metres a second, one to sixty-four; seconds it takes to get there; and where the engine stands until somebody comes: on the bridge over the hall. */
const SPEED = 0.36, GATHERS = 2.2, STANDS = 1.95;
/** Metres before the hole in the wall it is found when somebody steps out behind the house: it comes out over them. */
const BEFORE = 0.75;

interface Run { points: Float64Array; far: Float64Array; long: number }
function run(points: [number, number, number][]): Run {
  const n = points.length, far = new Float64Array(n + 1);
  points.forEach((p, i) => { const q = points[(i + 1) % n]; far[i + 1] = far[i] + Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]); });
  return { points: Float64Array.from(points.flat()), far, long: far[n] };
}
/** The spot `s` metres along it. */
function spot(r: Run, s: number, to: number[]): void {
  s = ((s % r.long) + r.long) % r.long;
  let lo = 0, hi = r.far.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (r.far[m] <= s) lo = m; else hi = m; }
  const t = (s - r.far[lo]) / Math.max(1e-9, r.far[lo + 1] - r.far[lo]), a = lo * 3, b = ((lo + 1) % (r.points.length / 3)) * 3;
  for (let k = 0; k < 3; k++) to[k] = r.points[a + k] * (1 - t) + r.points[b + k] * t;
}

/** Metres along it to where it goes through a wall for the nth time. axis: 0 across the house, 1 into it. */
function crossing(r: Run, axis: 0 | 1, at: number, nth: number): number {
  const n = r.points.length / 3, v = (i: number) => (axis ? -r.points[(i % n) * 3 + 2] : r.points[(i % n) * 3]);
  for (let i = 0; i < n; i++) if (v(i) > at !== v(i + 1) > at && nth-- === 0) return r.far[i] + ((at - v(i)) / (v(i + 1) - v(i))) * (r.far[i + 1] - r.far[i]);
  return 0;
}

/** Where one car is: its middle, which way it looks (as a yaw in the house's axes) and how steeply it climbs. */
export interface Placed { asset: string; x: number; y: number; z: number; yaw: number; climb: number }

/**
 * His train. It stands on the bridge over the hall until somebody comes in under it, and then goes round for as long as there is power: through the workshop, down over the fire, round the small street. When somebody has
 * gone out behind the house it takes the points in the hall and comes out through the kitchen's wall over them, down the trestle and round the garden.
 */
export class Line {
  private inner: Run;
  private outer: Run;
  /** Metres the engine's middle has gone along the run it is on, and the run before, which the last cars may still be on. */
  private s = STANDS;
  private now: Run;
  private was: Run;
  private speed = 0;
  private woken = false;
  private behind = false;
  /** What is on its way, by its place in LOADS. */
  readonly loaded = LOADS.map(() => false);
  private met = LOADS.map(() => false);
  readonly cars: Placed[] = CARS.map(([asset]) => ({ asset, x: 0, y: 0, z: 0, yaw: 0, climb: 0 }));

  constructor(private lot: Lot, private rails: Rails) {
    this.inner = run(rails.track); this.outer = run(rails.garden);
    this.now = this.was = this.inner;
    this.place();
  }

  get rolling(): number { return this.speed / SPEED; }

  /** `eye`: the visitor. `up`: how much power the house has. */
  update(eye: Vector3, up: number, dt: number, done: (what: string) => boolean, ahead?: { x: number; z: number }): void {
    const l = this.lot, dx = way(l.x, eye.x, W), dz = way(l.z, eye.z, D), c = Math.cos(l.yaw), s = Math.sin(l.yaw), x = dx * c - dz * s, y = -(dx * s + dz * c);
    if (Math.hypot(dx, dz) > 45) return;
    if (x > -1.1 && x < 9 && y > 0.3 && y < 7.6) this.woken = true;
    this.post(x, y, ahead && [ahead.x * c - ahead.z * s, -(ahead.x * s + ahead.z * c)], up, done);
    const behind = y > 7.75 && y < 30 && Math.abs(x) < 14;
    // Whoever has just stepped out sees nothing of what goes on indoors: so it is where it is wanted.
    if (behind && !this.behind && (this.now !== this.outer || this.s < this.rails.out - BEFORE)) { this.now = this.was = this.outer; this.s = this.rails.out - BEFORE; this.speed = SPEED * up; this.woken = true; }
    this.behind = behind;
    const goal = this.woken && up > 0.7 ? SPEED * up : 0;
    this.speed += (goal - this.speed) * (1 - Math.exp(-dt / (goal ? GATHERS : 0.6)));
    this.s += this.speed * dt;
    if (this.s >= this.now.long) { this.s -= this.now.long; this.was = this.now; this.now = this.behind ? this.outer : this.inner; }
    this.place();
  }

  /** What has been sent rides along until it has been found; it is put in and taken out where nobody sees it. And whoever has sent something meets it once: as soon as the whole train is out of their sight it comes out of the wall into the room they stand in, unless they have met it by then. */
  private post(x: number, y: number, ahead: [number, number] | undefined, up: number, done: (what: string) => boolean): void {
    // Seen is what no wall hides and what is not behind one's back.
    const seen = (c: Placed) => { const u = c.x - x, v = -c.z - y, d = Math.hypot(u, v); return clear([x, y], [c.x, -c.z]) && (!ahead || d < 1.2 || (u * ahead[0] + v * ahead[1]) / d > 0.25); };
    LOADS.forEach((l, i) => {
      if (done(l.got)) { this.met[i] = true; if (this.loaded[i] && !seen(this.cars[WAGON])) this.loaded[i] = false; return; }
      if (!done(l.sent)) return;
      if (!this.loaded[i] && !seen(this.cars[WAGON])) this.loaded[i] = true;
      if (this.met[i] || !this.loaded[i]) return;
      const hole = l.meets[roomOf(x, y)];
      if (seen(this.cars[WAGON]) && Math.hypot(this.cars[WAGON].x - x, -this.cars[WAGON].z - y) < 3) this.met[i] = true;
      else if (hole && !this.behind && up > 0.7 && !this.cars.some(seen)) { this.met[i] = true; this.now = this.was = this.inner; this.s = crossing(this.inner, ...hole) - 0.1; this.speed = 0.35 * SPEED * up; this.place(); }
    });
  }

  private place(): void {
    const a = [0, 0, 0], b = [0, 0, 0];
    let at = this.s;
    CARS.forEach(([, rear, front], i) => {
      if (i) at -= CARS[i - 1][1] + GAP + front;
      // Its trucks stand a third of its length off its middle.
      for (const [off, to] of [[front * 0.62, a], [-rear * 0.62, b]] as const) { const s = at + off; if (s < 0) spot(this.was, this.was.long + s, to); else if (s >= this.now.long) spot(this.now, s - this.now.long, to); else spot(this.now, s, to); }
      const p = this.cars[i], w = (rear * 0.62) / ((rear + front) * 0.62);
      p.x = b[0] + (a[0] - b[0]) * w; p.y = b[1] + (a[1] - b[1]) * w; p.z = b[2] + (a[2] - b[2]) * w;
      p.yaw = Math.atan2(a[0] - b[0], a[2] - b[2]); p.climb = Math.atan2(a[1] - b[1], Math.hypot(a[0] - b[0], a[2] - b[2]));
    });
  }
}
