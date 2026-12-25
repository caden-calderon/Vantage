import type { Floor, Lot } from './data';
import { D, W, way } from './layout';

/** What is underfoot. */
export type Surface = 'snow' | 'carpet' | 'wood' | 'lino' | 'tile' | 'concrete';

/** How high a step legs take: a floor higher than this over where one stands is somebody's ceiling. */
const STEP = 0.55;
/** Metres round the middle of a lot within which there can be floors. */
const REACH = 24;

/** The floors of houses one can walk into: how high one stands on them, and what they are of. Everywhere else there is only the snow. */
export class Floors {
  private houses: { x: number; y: number; z: number; floors: { poly: Float64Array; y: number; kind: Surface; box: [number, number, number, number] }[] }[] = [];

  constructor(floors: Floor[], lots: Lot[]) {
    const by = new Map<number, Floor[]>();
    for (const f of floors) (by.get(f.circuit) ?? by.set(f.circuit, []).get(f.circuit)!).push(f);
    for (const [circuit, some] of by) {
      const { x, y, z } = lots[circuit - 1];
      this.houses.push({ x, y, z, floors: some.map(({ poly, y, kind }) => {
        const xs = poly.map((p) => p[0] - x), zs = poly.map((p) => p[1] - z);
        return { poly: Float64Array.from(poly.flatMap((_, i) => [xs[i], zs[i]])), y, kind, box: [Math.min(...xs), Math.max(...xs), Math.min(...zs), Math.max(...zs)] as [number, number, number, number] };
      }) });
    }
  }

  /** As `find`, and across the hair's breadth that may gape between two rooms' floors: nobody falls through that, or is lifted to the floor above. */
  at(x: number, z: number, y?: number): { y: number; kind: Surface } | null {
    const here = this.find(x, z, y);
    if (y === undefined || (here && here.y <= y + STEP)) return here;
    for (const [u, v] of [[0.06, 0], [-0.06, 0], [0, 0.06], [0, -0.06]]) { const near = this.find(x + u, z + v, y); if (near && near.y <= y + STEP) return near; }
    return null;
  }
  /** The floor at a spot, or nothing. Where some lie over each other, the highest that somebody standing at height y can step on; without y, of those on the ground. */
  private find(x: number, z: number, y?: number): { y: number; kind: Surface } | null {
    let found: { y: number; kind: Surface } | null = null, low: { y: number; kind: Surface } | null = null;
    for (const h of this.houses) {
      const u = way(h.x, x, W), v = way(h.z, z, D);
      if (u * u + v * v > REACH * REACH) continue;
      for (const f of h.floors) {
        if (u < f.box[0] || u > f.box[1] || v < f.box[2] || v > f.box[3]) continue;
        let inside = false;
        const q = f.poly, n = q.length;
        for (let i = 0, j = n - 2; i < n; j = i, i += 2) if (q[i + 1] > v !== q[j + 1] > v && u < ((q[j] - q[i]) * (v - q[i + 1])) / (q[j + 1] - q[i + 1]) + q[i]) inside = !inside;
        if (!inside) continue;
        if (!low || f.y < low.y) low = f;
        if (f.y <= (y ?? h.y + 0.6) + STEP && (!found || f.y > found.y)) found = f;
      }
    }
    return found ?? low;
  }
  /** Whether that is under a roof. */
  indoors(x: number, z: number): boolean { const f = this.at(x, z); return !!f && f.kind !== 'snow'; }
}
