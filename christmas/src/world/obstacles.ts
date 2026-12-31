import type { Vector3 } from 'three/webgpu';
import type { Solid } from './data';
import { D, W, mod, way } from './layout';

const BIN = 8, ACROSS = W / BIN, DOWN = D / BIN, BODY = 0.27, SLIM = 0.17, EYE = 1.62, FAR = 60;
interface Block { x: number; z: number; r: number; top: number; y?: number; poly?: Float64Array; until?: string; from?: string }
/** Metres over and under a floor between which what stands on it is in one's way. */
const OVER = 1.9, UNDER = 1.2;
/** Metres: how much room the lens needs about it, and how tall a thing has to be to be in its way. */
const FACE = 0.14, CHEST = 1.2;

/** What a body cannot walk through: walls, trunks, cars. Looked up by squares of ground. */
export class Obstacles {
  private bins: Block[][] = Array.from({ length: ACROSS * DOWN }, () => []);

  constructor(solids: Solid[], private done: (what: string) => boolean = () => false) {
    for (const s of solids) {
      // One can step up on what is lower than a knee.
      if (s.top < 0.45) continue;
      let b: Block;
      if (s.poly) {
        const x = s.poly.reduce((a, p) => a + p[0], 0) / s.poly.length, z = s.poly.reduce((a, p) => a + p[1], 0) / s.poly.length;
        let area = 0;
        s.poly.forEach((p, i) => { const q = s.poly![(i + 1) % s.poly!.length]; area += p[0] * q[1] - q[0] * p[1]; });
        const round = area > 0 ? s.poly : [...s.poly].reverse();
        b = { x, z, top: s.top, r: Math.max(...s.poly.map((p) => Math.hypot(p[0] - x, p[1] - z))), poly: Float64Array.from(round.flatMap((p) => [p[0] - x, p[1] - z])) };
      } else b = { x: s.at![0], z: s.at![1], top: s.top, r: s.r! };
      b.y = s.y; b.until = s.until; b.from = s.from;
      const reach = b.r + BODY + 0.1;
      for (let i = Math.floor((b.x - reach) / BIN); i <= Math.floor((b.x + reach) / BIN); i++) for (let j = Math.floor((b.z - reach) / BIN); j <= Math.floor((b.z + reach) / BIN); j++) this.bins[mod(j, DOWN) * ACROSS + mod(i, ACROSS)].push(b);
    }
  }

  /** Out of whatever a body stands in, by the shortest way; corners are given a few tries. Indoors one turns a shoulder and draws in the coat: `slim`, 0 to 1. */
  confine(p: Vector3, slim = 0): void { this.out(p, BODY + (SLIM - BODY) * slim, 0); }

  /** The same for the eyes, which go a little aside and ahead of the body: never so near to a wall that one sees into it. They pass over a table. */
  clear(p: Vector3): void { this.out(p, FACE, CHEST); }

  private out(p: Vector3, body: number, least: number): void {
    for (let tries = 0; tries < 6; tries++) {
      let moved = false;
      for (const b of this.bins[mod(Math.floor(p.z / BIN), DOWN) * ACROSS + mod(Math.floor(p.x / BIN), ACROSS)]) {
        if (b.top < least || (b.until && this.done(b.until)) || (b.from && !this.done(b.from))) continue;
        if (b.y !== undefined && (p.y > b.y + OVER || p.y < b.y - UNDER)) continue;
        const x = way(b.x, p.x, W), z = way(b.z, p.z, D);
        if (x * x + z * z > (b.r + body) ** 2) continue;
        if (!b.poly) { const d = Math.max(1e-4, Math.hypot(x, z)), out = b.r + body - d; if (out > 1e-5) { p.x += (x / d) * out; p.z += (z / d) * out; moved = true; } continue; }
        // Distance to the outline, and whether inside: every side seen from the same hand.
        let near = 1e9, nx = 0, nz = 0, inside = true;
        const q = b.poly, n = q.length;
        for (let i = 0; i < n; i += 2) {
          const ax = q[i], az = q[i + 1], ex = q[(i + 2) % n] - ax, ez = q[(i + 3) % n] - az, long = ex * ex + ez * ez, t = Math.min(1, Math.max(0, ((x - ax) * ex + (z - az) * ez) / long)), dx = x - ax - ex * t, dz = z - az - ez * t, d = Math.hypot(dx, dz), side = (x - ax) * ez - (z - az) * ex;
          if (side > 0) inside = false;
          if (d < near) { near = d; const l = Math.sqrt(long); if (d > 1e-5) { nx = dx / d; nz = dz / d; } else { nx = ez / l; nz = -ex / l; } }
        }
        const out = inside ? near + body : body - near;
        if (out > 1e-5) { const s = inside ? -1 : 1; p.x += nx * s * out; p.z += nz * s * out; moved = true; }
      }
      if (!moved) return;
    }
  }

  /** Metres to what eyes looking this way settle on: the snow, or the nearest wall or trunk. */
  sight(p: Vector3, yaw: number, pitch: number): number {
    const flat = Math.cos(pitch), dx = -Math.sin(yaw) * flat, dz = -Math.cos(yaw) * flat, fall = -Math.sin(pitch);
    let d = fall > 0.02 ? EYE / fall : FAR;
    for (let s = 1; s < Math.min(d, 24); s += 1.2) {
      const x = p.x + dx * s, z = p.z + dz * s;
      for (const b of this.bins[mod(Math.floor(z / BIN), DOWN) * ACROSS + mod(Math.floor(x / BIN), ACROSS)]) if (Math.hypot(way(b.x, x, W), way(b.z, z, D)) < b.r) { d = s; break; }
    }
    return Math.min(FAR, d);
  }
}
