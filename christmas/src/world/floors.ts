import type { Floor, Lot } from './data';
import { D, W, way } from './layout';

/** What is underfoot. */
export type Surface = 'snow' | 'carpet' | 'wood' | 'lino' | 'tile' | 'concrete';

/** Metres round the middle of a lot within which there can be floors. */
const REACH = 24;

/** The floors of houses one can walk into: how high one stands on them, and what they are of. Everywhere else there is only the snow. */
export class Floors {
  private houses: { x: number; z: number; floors: { poly: Float64Array; y: number; kind: Surface; box: [number, number, number, number] }[] }[] = [];

  constructor(floors: Floor[], lots: Lot[]) {
    const by = new Map<number, Floor[]>();
    for (const f of floors) (by.get(f.circuit) ?? by.set(f.circuit, []).get(f.circuit)!).push(f);
    for (const [circuit, some] of by) {
      const { x, z } = lots[circuit - 1];
      this.houses.push({ x, z, floors: some.map(({ poly, y, kind }) => {
        const xs = poly.map((p) => p[0] - x), zs = poly.map((p) => p[1] - z);
        return { poly: Float64Array.from(poly.flatMap((_, i) => [xs[i], zs[i]])), y, kind, box: [Math.min(...xs), Math.max(...xs), Math.min(...zs), Math.max(...zs)] as [number, number, number, number] };
      }) });
    }
  }

  /** The floor at a spot, the highest if some lie over each other, or nothing. */
  at(x: number, z: number): { y: number; kind: Surface } | null {
    let found: { y: number; kind: Surface } | null = null;
    for (const h of this.houses) {
      const u = way(h.x, x, W), v = way(h.z, z, D);
      if (u * u + v * v > REACH * REACH) continue;
      for (const f of h.floors) {
        if (u < f.box[0] || u > f.box[1] || v < f.box[2] || v > f.box[3] || (found && found.y >= f.y)) continue;
        let inside = false;
        const q = f.poly, n = q.length;
        for (let i = 0, j = n - 2; i < n; j = i, i += 2) if (q[i + 1] > v !== q[j + 1] > v && u < ((q[j] - q[i]) * (v - q[i + 1])) / (q[j + 1] - q[i + 1]) + q[i]) inside = !inside;
        if (inside) found = f;
      }
    }
    return found;
  }
  /** Whether that is under a roof. */
  indoors(x: number, z: number): boolean { const f = this.at(x, z); return !!f && f.kind !== 'snow'; }
}
