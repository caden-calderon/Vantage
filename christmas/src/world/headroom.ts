import type { Vector3 } from 'three/webgpu';
import type { Lot, World } from './data';
import { D, W, way } from './layout';

/** Metres a lens has to stay off whatever it could see into; metres up from which one is on the upper storey; how far round a house its map reaches. */
const FREE = 0.105, UPSTAIRS = 2.3, REACH = 16;

interface Map { lot: Lot; c: number; s: number; storeys: (Uint8Array | undefined)[]; rows: number; cols: number }

/**
 * Slopes, curtains, a door that stands open, the edge of a low roof: whatever is at the height of somebody's face, as tools/headroom.py found it in the shapes themselves. The solids say
 * where a body cannot go; this keeps the head out of what nobody thought of.
 */
export class Headroom {
  private maps: Map[] = [];
  private cell = 1;
  private most = 1;
  private deep = 0;
  private corner = [0, 0];

  constructor({ head, crate }: Pick<World, 'head' | 'crate'>) {
    const rooms = head.rooms;
    if (!rooms) return;
    ({ cell: this.cell, most: this.most, deep: this.deep, corner: this.corner } = rooms);
    rooms.of.forEach(([k, up], i) => {
      const lot = head.lots[k], [rows, cols] = crate.shape(`room_${i}`);
      let m = this.maps.find((q) => q.lot === lot);
      if (!m) this.maps.push((m = { lot, c: Math.cos(lot.yaw), s: Math.sin(lot.yaw), storeys: [], rows, cols }));
      m.storeys[up] = crate.get<Uint8Array>(`room_${i}`);
    });
  }

  /** Metres to the nearest thing at texel coordinates; less than nothing within it. */
  private far(m: Map, map: Uint8Array, i: number, j: number): number {
    const a = Math.floor(i), b = Math.floor(j), u = i - a, v = j - b;
    if (a < 0 || b < 0 || a >= m.cols - 1 || b >= m.rows - 1) return this.most;
    const o = b * m.cols + a;
    return (((map[o] * (1 - u) + map[o + 1] * u) * (1 - v) + (map[o + m.cols] * (1 - u) + map[o + m.cols + 1] * u) * v) / 255) * (this.most + this.deep) - this.deep;
  }

  /** Moves a point, its y the feet's, to where a face has room. Whether it had to. */
  clear(p: Vector3): boolean {
    let moved = false;
    for (const m of this.maps) {
      const dx = way(m.lot.x, p.x, W), dz = way(m.lot.z, p.z, D);
      if (dx * dx + dz * dz > REACH * REACH) continue;
      const map = m.storeys[p.y - m.lot.y > UPSTAIRS ? 1 : 0];
      if (!map) continue;
      let i = (m.c * dx - m.s * dz - this.corner[0]) / this.cell - 0.5, j = (-(m.s * dx + m.c * dz) - this.corner[1]) / this.cell - 0.5;
      const i0 = i, j0 = j;
      for (let k = 0; k < 4; k++) {
        const d = this.far(m, map, i, j);
        if (d >= FREE - 1e-4) break;
        const u = this.far(m, map, i + 1, j) - this.far(m, map, i - 1, j), v = this.far(m, map, i, j + 1) - this.far(m, map, i, j - 1), l = Math.hypot(u, v);
        if (l < 1e-4) break;
        const s = (FREE - d) / this.cell / l;
        i += u * s; j += v * s;
      }
      if (i === i0 && j === j0) continue;
      const a = (i - i0) * this.cell, b = (j - j0) * this.cell;
      p.x += a * m.c - b * m.s; p.z -= a * m.s + b * m.c;
      moved = true;
    }
    return moved;
  }
}
