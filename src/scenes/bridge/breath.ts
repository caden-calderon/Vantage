import { Vector3, Vector4 } from 'three/webgpu';
import { uniform } from 'three/tsl';
import { shader } from '../../core/shader';
import { airLight } from './light';

const PUFFS = 4;

/** Warm breath in the cold: a few soft clouds that leave the mouth, slow down within an arm's length, spread and are blown away. */
export class Breath {
  /** Each cloud's place from the eye, and its size. */
  readonly clouds = Array.from({ length: PUFFS }, () => uniform(new Vector4(0, -9, 0, 0.1)));
  /** How much of what is behind the middle of each cloud it hides. */
  readonly thickness = uniform(new Vector4());
  private puffs = Array.from({ length: PUFFS }, () => ({ at: new Vector3(0, -99, 0), speed: new Vector3(), age: 99, full: 0 }));
  private next = 0;
  private given = 0;

  /** `out` counts breaths; it is past `from` of each while air leaves. */
  update(dt: number, eye: Vector3, ahead: Vector3, up: Vector3, walk: Vector3, gale: Vector3, out: number, from: number, effort: number): void {
    const b = (out % 1 - from) / (1 - from), due = Math.floor(out) * 2 + (b > 0.5 ? 2 : b > 0.12 ? 1 : 0);
    if (due > this.given) {
      const p = this.puffs[this.next];
      this.next = (this.next + 1) % PUFFS;
      p.at.copy(eye).addScaledVector(up, -0.075).addScaledVector(ahead, 0.1);
      p.speed.copy(walk).addScaledVector(ahead, 1.0 + 0.9 * effort).addScaledVector(up, -0.16);
      p.age = 0;
      p.full = (b > 0.5 ? 0.75 : 1) * (0.7 + 0.8 * effort);
    }
    this.given = due;
    const t = this.thickness.value, slow = 1 - Math.exp(-dt * 3.2);
    this.puffs.forEach((p, i) => {
      p.age += dt;
      // Lower and slower air than the snow falls through, and breath is warm enough to rise.
      p.speed.x += (gale.x * 0.2 - p.speed.x) * slow; p.speed.y += (0.13 - p.speed.y) * slow; p.speed.z += (gale.z * 0.2 - p.speed.z) * slow;
      p.at.addScaledVector(p.speed, dt);
      const r = 0.045 + 0.3 * (1 - Math.exp(-p.age * 1.4));
      this.clouds[i].value.set(p.at.x - eye.x, p.at.y - eye.y, p.at.z - eye.z, r);
      t.setComponent(i, p.age > 5 ? 0 : Math.min(0.3, (p.full * 0.013 * Math.min(1, p.age / 0.35) * Math.exp(-p.age / 1.5)) / (r * r)));
    });
  }

  /** The world was moved under the walker. */
  shift(z: number): void { for (const p of this.puffs) p.at.z += z; }

  clear(): void { for (const p of this.puffs) p.age = 99; this.thickness.value.set(0, 0, 0, 0); this.given = 0; }
}

/** Breath in front of the eye along v: its light, and how much it hides. */
export const mist = shader(`
fn mist(v: vec3f, eye: vec3f, air: vec3f, a: vec4f, b: vec4f, c: vec4f, d: vec4f, thickness: vec4f, t: f32, cloud: texture_3d<f32>, cloudS: sampler) -> vec2f {
  var puffs = array<vec4f, 4>(a, b, c, d);
  var hidden = 0.0;
  for (var i = 0; i < 4; i++) {
    let p = puffs[i];
    if (thickness[i] < 0.002) { continue; }
    let along = dot(p.xyz, v);
    let off = (p.xyz - v * along) / p.w;
    let far2 = dot(off, off);
    if (far2 > 6.0) { continue; }
    // The part of it that is ahead of the eye rather than behind.
    let front = smoothstep(-0.9, 1.1, along / p.w);
    // Curls that belong to the cloud and stretch as it grows.
    let q = off * 0.2 + vec3f(f32(i) * 0.31, t * 0.035, thickness[i] * 0.4);
    let curl = textureSampleLevel(cloud, cloudS, q, 0.0).x + 0.5 * textureSampleLevel(cloud, cloudS, q * 2.3 + 0.4, 0.0).x;
    hidden += thickness[i] * front * exp(-far2 * 1.15) * smoothstep(0.2, 1.28, curl) * 1.55;
  }
  if (hidden < 0.001) { return vec2f(0.0); }
  let seen = 1.0 - exp(-hidden);
  return vec2f(seen * 2.6 * airLight(eye + v * 0.45, v, air), seen);
}`, [airLight]);
