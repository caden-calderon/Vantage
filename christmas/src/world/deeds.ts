import { DataTexture, DataUtils, HalfFloatType, NearestFilter, RGBAFormat, type Vector3 } from 'three/webgpu';
import { texture } from 'three/tsl';
import type { Lot, World } from './data';
import { D, W, way } from './layout';

/**
 * Something a visitor does by walking, in a house's own metres (x right, y back into it): comes into a part of it, or leaves it again. `after`: only once that has been done. `flash`: a lamp goes off
 * there in that moment, from where and toward what, and `out` of which doorway its light jumps (x, up, z in the page's axes, before the lot is turned).
 */
export interface Deed { lot: number; name: string; box: [number, number, number, number]; on: 'enter' | 'leave'; upper: boolean; after?: string; flash?: { at: [number, number, number]; to: [number, number, number]; out?: [[number, number, number], [number, number, number]] } }
/**
 * A part of a house's shapes that answers to it: whatever lies in the box from `lo` to `hi` (the page's axes, before the lot is turned). It `swings` round a hinge, `comes`, `goes`, `blinks` until it is done, or `burns` while a
 * house has light. `until`: a deed that takes away again what came. `when` is a deed of the same house, `HOUSE/deed` of another, `flown` once he has passed over, `been:HOUSE` once one has stood at that door, or `lit:HOUSE`. `until` and a deed's `after` likewise.
 */
export interface Piece { lot: number; name: string; lo: [number, number, number]; hi: [number, number, number]; does: 'swings' | 'comes' | 'goes' | 'burns' | 'blinks'; when: string; until?: string; hinge?: [number, number]; turn?: number; takes: number }

/** Pieces a house can have, and how far past an edge one has to be to have left: nothing may flutter on a threshold. */
const MOST = 64, SURE = 0.3;
/** Metres round a front door within which one has been at a house. */
const DOOR = 3.2;
const f = (n: number) => n.toFixed(5);
/** What has to be done, as `done` keeps it, for something said in that house: a deed of its own, `HOUSE/deed` of another, `been:HOUSE`, or `flown`, once somebody has passed over. */
const asked = (what: string, house: string) => (what.startsWith('been:') ? `${what.slice(5)}/been` : what === 'flown' || what.includes('/') ? what : `${house}/${what}`);
const eased = (t: number) => t * t * (3 - 2 * t);

/** What has been done tonight, and what it changed. Nothing in here goes by a clock: only a thing that has been set going takes its second to get there. */
export class Deeds {
  readonly done = new Set<string>();
  /** How far each piece has got, 0 to 1: a row for every lot. */
  private readonly states: DataTexture;
  private at: Float32Array;
  private inside = new Set<Deed>();
  private byLot = new Map<number, Piece[]>();
  private deeds: Deed[];
  private lots: Lot[];
  private clock = 0;
  /** The moment something is done. */
  onDeed: (lot: string, name: string, deed: Deed | null) => void = () => {};

  constructor(world: World) {
    const { lots, pieces = [], deeds = [] } = world.head;
    this.lots = lots; this.deeds = deeds;
    for (const p of pieces) (this.byLot.get(p.lot) ?? this.byLot.set(p.lot, []).get(p.lot)!).push(p);
    for (const [lot, all] of this.byLot) if (all.length > MOST) throw new Error(`${lots[lot].name} has ${all.length} pieces that move; there is room for ${MOST}`);
    this.at = new Float32Array(MOST * lots.length);
    this.states = new DataTexture(new Uint16Array(MOST * lots.length * 4), MOST, lots.length, RGBAFormat, HalfFloatType);
    this.states.minFilter = this.states.magFilter = NearestFilter; this.states.needsUpdate = true;
  }

  /** For whoever draws the house on that lot: moves what lies in a piece, and turns its normal. Nothing for a house without any. */
  code(lot: number): { place: string; turn: string; inputs: { states: unknown } } | null {
    const all = this.byLot.get(lot);
    if (!all?.length) return null;
    const v = (p: readonly number[]) => `vec3f(${p.map(f).join(', ')})`, low = [0, 1, 2].map((k) => Math.min(...all.map((p) => p.lo[k]))), high = [0, 1, 2].map((k) => Math.max(...all.map((p) => p.hi[k])));
    const how = (i: number) => `textureLoad(states, vec2i(${i}, ${lot}), 0).x`, about = (p: Piece, i: number) => `let a = ${f(p.turn ?? 0)} * ${how(i)}; let c = cos(a); let s = sin(a);`;
    const within = (body: (p: Piece, i: number) => string) => all.map((p, i) => { const b = body(p, i); return b && `    if (all(q >= ${v(p.lo)}) && all(q <= ${v(p.hi)})) { ${b} }`; }).filter(Boolean).join(' else\n');
    return {
      place: `  if (all(q >= ${v(low)}) && all(q <= ${v(high)})) {\n${within((p, i) => (p.does === 'swings' ? `${about(p, i)} let o = q.xz - vec2f(${f(p.hinge![0])}, ${f(p.hinge![1])}); q = vec3f(${f(p.hinge![0])} + o.x * c + o.y * s, q.y, ${f(p.hinge![1])} - o.x * s + o.y * c);`
        : `q = mix(${v(p.lo.map((x, k) => (x + p.hi[k]) / 2))}, q, ${p.does === 'goes' ? '1.0 - ' : ''}${how(i)});`))}\n  }\n`,
      turn: all.some((p) => p.does === 'swings') ? within((p, i) => (p.does === 'swings' ? `${about(p, i)} n = vec3f(n.x * c + n.z * s, n.y, n.z * c - n.x * s);` : '')) : '',
      inputs: { states: texture(this.states) },
    };
  }

  /** What in this house burns on another house's wires, by that house's circuit: its light comes and goes with theirs, and not with the room it stands in. */
  wires(lot: number): { lo: Piece['lo']; hi: Piece['hi']; circuit: number }[] {
    return (this.byLot.get(lot) ?? []).filter((p) => p.does === 'burns' && p.when.startsWith('lit:')).map((p) => ({ lo: p.lo, hi: p.hi, circuit: this.lots.findIndex((l) => l.name === p.when.slice(4)) + 1 }));
  }

  /** The circuit of the house in which somebody stands before such lights, or 0: from there one watches the others come back, so it has to be the last. */
  watched(feet: Vector3): number {
    return this.lots.findIndex((l, i) => { const [x, y] = this.own(l, feet); return this.wires(i).some((p) => Math.hypot((p.lo[0] + p.hi[0]) / 2 - x, -(p.lo[2] + p.hi[2]) / 2 - y) < 2.2); }) + 1;
  }

  /** How far a house's `swings` have got, the furthest of them: for light that falls out of what they opened. */
  opened(lot: number): number { let most = 0; this.byLot.get(lot)?.forEach((p, i) => { if (p.does === 'swings') most = Math.max(most, this.at[lot * MOST + i]); }); return most; }

  /** Whether that has been done, `HOUSE/deed` as solids name it. */
  has(what: string): boolean { return this.done.has(what); }

  /** He has passed over: every house may answer to that. */
  flown(): void { this.done.add('flown'); }

  private own(l: Lot, p: Vector3): [number, number] {
    const x = way(l.x, p.x, W), z = way(l.z, p.z, D), c = Math.cos(l.yaw), s = Math.sin(l.yaw);
    return [x * c - z * s, -(x * s + z * c)];
  }

  private does(lot: number, name: string, deed: Deed | null): void {
    const key = `${this.lots[lot].name}/${name}`;
    if (this.done.has(key)) return;
    this.done.add(key);
    this.onDeed(this.lots[lot].name, name, deed);
  }

  /** `feet`: where the visitor stands. `up`: how much power each circuit has. Without `dt` everything is at once where it is going. */
  update(feet: Vector3, up: Float32Array, dt: number): void {
    this.clock += dt;
    this.lots.forEach((l, i) => { const [x, y] = this.own(l, feet); if (Math.abs(x) < DOOR && y > -DOOR && y < 9) this.does(i, 'been', null); });
    for (const d of this.deeds) {
      const l = this.lots[d.lot], [x, y] = this.own(l, feet), [x0, y0, x1, y1] = d.box, was = this.inside.has(d), more = was ? SURE : 0, level = feet.y - l.y > 2 === d.upper;
      const is = level && x > x0 - more && x < x1 + more && y > y0 - more && y < y1 + more;
      if (is === was) continue;
      if (is) this.inside.add(d); else this.inside.delete(d);
      if (is === (d.on === 'enter') && (!d.after || this.done.has(asked(d.after, l.name)))) this.does(d.lot, d.name, d);
    }
    let changed = false;
    const out = this.states.image.data as unknown as Uint16Array;
    for (const [lot, all] of this.byLot) all.forEach((p, i) => {
      const [what, whose] = p.when.split(':'), k = lot * MOST + i;
      const goal = p.does === 'blinks' ? (this.done.has(asked(p.when, this.lots[lot].name)) || up[lot + 1] < 0.5 ? 0 : this.clock % 1 < 0.5 ? 1 : 0) : what === 'lit' ? Math.min(1, up[this.lots.findIndex((l) => l.name === whose) + 1] * 1.2) : this.done.has(asked(p.when, this.lots[lot].name)) && !(p.until && this.done.has(asked(p.until, this.lots[lot].name))) ? 1 : 0;
      if (this.at[k] === goal) return;
      const way_ = goal - this.at[k], step = dt / Math.max(0.01, p.takes);
      this.at[k] = !dt || Math.abs(way_) <= step ? goal : this.at[k] + Math.sign(way_) * step;
      out[k * 4] = DataUtils.toHalfFloat(p.does === 'swings' ? eased(this.at[k]) : this.at[k]);
      changed = true;
    });
    if (changed) this.states.needsUpdate = true;
  }

  dispose(): void { this.states.dispose(); }
}
