import { Vector3, Vector4 } from 'three/webgpu';
import { uniform } from 'three/tsl';
import { shader } from '../core/shader';
import { airAt, heaven } from './light';

/** One breath leaves as a short train of parcels that run into each other. The first goes fastest and carries most. When each leaves, as a share of the exhale: */
const LEAVES = [0.03, 0.11, 0.2, 0.31];
const PARCELS = LEAVES.length;
/** By the nose both sides at once, and a little after. */
const NOSTRILS = [0.03, 0.03, 0.2, 0.2];

const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/**
 * Warm breath in the cold: one soft puff for each breath that shows. It leaves below the eyes, slides ahead and a little down, stops within
 * an arm's length, unrolls into wisps and goes with the wind, and is gone before the next.
 */
export class Breath {
  /** Each parcel's place from the eye, and its size. */
  readonly clouds = Array.from({ length: PARCELS }, () => uniform(new Vector4(0, -9, 0, 0.1)));
  /** How much of what is behind the middle of each parcel it hides. */
  readonly thickness = uniform(new Vector4());
  private parcels = Array.from({ length: PARCELS }, () => ({ at: new Vector3(0, -99, 0), speed: new Vector3(), gone: 0, age: 99, full: 0, life: 1 }));
  private taken = -1;
  private left = PARCELS;

  /**
   * `out` counts breaths; it is past `from` of each while air leaves. `depth` is how much of this one shows, `period` how many seconds it takes,
   * `effort` how hard it is blown; `nose` whether it comes that way: then it is two thin puffs that go down, one from each side.
   */
  update(dt: number, eye: Vector3, ahead: Vector3, up: Vector3, walk: Vector3, gale: Vector3, out: number, from: number, depth: number, period: number, effort: number, nose = false): void {
    const b = (out % 1 - from) / (1 - from), k = Math.floor(out);
    // After a cut, a breath already half out is let go.
    if (k !== this.taken) { this.left = this.taken < 0 && b > 0 ? PARCELS : 0; this.taken = k; }
    const leaves = nose ? NOSTRILS : LEAVES;
    while (this.left < PARCELS && b > leaves[this.left]) {
      const i = this.left++, p = this.parcels[i], late = i / (PARCELS - 1);
      if (depth < 0.02) { p.age = 99; continue; }
      p.at.copy(eye).addScaledVector(up, -0.078).addScaledVector(ahead, 0.05);
      const hard = (1.55 + 0.7 * effort) * (1 - 0.45 * late);
      p.speed.copy(walk).addScaledVector(ahead, hard).addScaledVector(up, -0.27 * hard);
      if (nose) {
        // Aside of the way one looks, and level.
        const side = i % 2 ? 1 : -1, x = ahead.y * up.z - ahead.z * up.y, z = ahead.x * up.y - ahead.y * up.x;
        p.at.x += 0.012 * side * x; p.at.z += 0.012 * side * z; p.at.addScaledVector(up, 0.012);
        // No steeper than that, or it is gone under the edge of the picture before it shows.
        p.speed.copy(walk).addScaledVector(ahead, 1.35 - 0.35 * late).addScaledVector(up, -0.3); p.speed.x += 0.2 * side * x; p.speed.z += 0.2 * side * z;
      }
      p.age = p.gone = 0;
      p.full = depth * (1 - 0.45 * late);
      // Over well before the lungs are full again.
      p.life = Math.min(nose ? 1.6 : 2.6, period * 0.62) * (1 - 0.25 * late);
    }
    const t = this.thickness.value;
    this.parcels.forEach((p, i) => {
      p.age += dt;
      if (p.age > p.life) { t.setComponent(i, 0); return; }
      // Lower and slower air than the snow falls through; some of it is carried along with a walking body, less and less.
      const slow = 1 - Math.exp(-dt * 3), carried = 0.85 * Math.exp(-p.age / 1.2), blown = 0.04 + 0.2 * smooth(0.3, 1.6, p.age);
      p.speed.x += (gale.x * blown + walk.x * carried - p.speed.x) * slow; p.speed.y += (0.035 - p.speed.y) * slow; p.speed.z += (gale.z * blown + walk.z * carried - p.speed.z) * slow;
      p.at.addScaledVector(p.speed, dt);
      p.gone += dt * Math.hypot(p.speed.x - walk.x, p.speed.y, p.speed.z - walk.z);
      const x = p.at.x - eye.x, y = p.at.y - eye.y, z = p.at.z - eye.z, d = Math.hypot(x, y, z), r = 0.022 + 0.13 * Math.min(p.gone, 0.6) + 0.032 * p.age;
      this.clouds[i].value.set(x, y, z, r);
      // Too near to see, or drifting up into the middle of the view: thinned to nothing, or it would be fog on a lens.
      const below = -(x * up.x + y * up.y + z * up.z) / d, seen = smooth(0.1, 0.26, d) * (0.12 + 0.88 * smooth(0.1, 0.38, below));
      t.setComponent(i, seen * p.full * Math.min(0.42, 0.0038 / (r * r)) * smooth(0, 0.12, p.age) * (1 - smooth(0.15, 1, p.age / p.life)));
    });
  }

  /** The world was moved under the walker. */
  shift(x: number, z: number): void { for (const p of this.parcels) { p.at.x += x; p.at.z += z; } }

  clear(): void { for (const p of this.parcels) p.age = 99; this.thickness.value.set(0, 0, 0, 0); this.taken = -1; this.left = PARCELS; }
}

/** Breath in front of the eye along v: its light, and how much it hides. */
export const mist = shader(`
fn mist(v: vec3f, eye: vec3f, night: vec3f, a: vec4f, b: vec4f, c: vec4f, d: vec4f, thickness: vec4f, t: f32, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  let most = thickness.x + thickness.y + thickness.z + thickness.w;
  if (most < 0.004) { return vec4f(0.0); }
  var parcels = array<vec4f, 4>(a, b, c, d);
  var hidden = 0.0;
  var depth = 0.0;
  for (var i = 0; i < 4; i++) {
    let p = parcels[i];
    let along = dot(p.xyz, v);
    let off = (p.xyz - v * along) / p.w;
    // The part of it that is ahead of the eye rather than behind.
    let h = thickness[i] * exp(-1.1 * dot(off, off)) * smoothstep(-0.9, 1.1, along / p.w);
    hidden += h; depth += h * along;
  }
  if (hidden < 0.003) { return vec4f(0.0); }
  // One pattern for the whole puff, held by its front and stretched as that grows, so the parcels never show. It turns over slowly.
  let age = smoothstep(0.05, 0.17, a.w);
  // The pattern's own grid is turned askew, or looking along the bridge would show its straight edges.
  let g = (v * (depth / hidden) - a.xyz) / (0.08 + 0.5 * a.w) * 0.58;
  let q = vec3f(dot(g, vec3f(0.74, 0.52, 0.43)), dot(g, vec3f(-0.6, 0.79, 0.08)) - t * 0.045, dot(g, vec3f(-0.3, -0.32, 0.9)) + t * 0.03);
  let fold = textureSampleLevel(cloud, cloudS, q * 0.55 + 0.3, 0.0).x - 0.5;
  let w = q + vec3f(fold, -0.8 * fold, 0.6 * fold) * 0.24;
  let curl = 0.64 * textureSampleLevel(cloud, cloudS, w, 0.0).x + 0.36 * textureSampleLevel(cloud, cloudS, w * 2.7 + 0.4, 0.0).x;
  // Thick air stays whole; thin edges, and all of it later on, come apart into wisps.
  let core = hidden / most;
  let whole = smoothstep(0.3 + 0.12 * age, 1.0, curl + 0.3 * core * (1.0 - 0.6 * age));
  let seen = 0.72 * (1.0 - exp(-hidden * whole * 2.1));
  return vec4f(seen * 1.2 * (airAt(eye + v * 0.45, sodium, air3, mains, smooth_) * 0.1 + heaven(v, night)), seen);
}`, [airAt, heaven]);
