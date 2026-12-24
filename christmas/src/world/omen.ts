import { Vector3, Vector4 } from 'three/webgpu';
import { uniform } from 'three/tsl';
import { shader } from '../core/shader';

/** Metres up, metres a second, and how long it is in sight. */
const HIGH = 62, SPEED = 13, LASTS = 17;

/**
 * Something passes over, far up in the snow. It is never drawn: it is where the clouds' own glow is missing, a line of small shapes that seem to run and a larger one behind them,
 * with one dull red point at the front. x: how much of the sky it takes away, y: the red.
 */
export const omen = shader<'vec2'>(`
fn omen(eye: vec3f, v: vec3f, at: vec3f, way: vec4f, t: f32) -> vec2f {
  if (way.w <= 0.0 || v.y < 0.12) { return vec2f(0.0); }
  let d = (${HIGH}.0 - eye.y) / v.y; let hit = eye.xz + v.xz * d;
  let o = hit - at.xz; let fwd = way.xy; let x = dot(o, fwd); let y = dot(o, vec2f(-fwd.y, fwd.x));
  if (abs(y) > 6.0 || x > 5.0 || x < -22.0) { return vec2f(0.0); }
  // Softer the more snow there is between.
  let soft = 0.22 + d * 0.0035;
  var dark = 0.0;
  for (var i = 0; i < 4; i++) {
    let lead = -2.7 * f32(i); let bob = 0.18 * sin(t * 7.0 + f32(i) * 1.9);
    for (var s = -1.0; s < 2.0; s += 2.0) {
      let q = vec2f(x - lead - bob - 0.25 * s, y - s * 0.62 - 0.1 * sin(t * 1.1 - f32(i) * 0.7) * (1.0 + f32(i) * 0.4));
      let body = length(q / vec2f(0.86, 0.27)) - 1.0; let neck = length((q - vec2f(0.98, 0.05 * s)) / vec2f(0.36, 0.17)) - 1.0;
      // Legs reach out and gather again.
      let reach = 0.5 + 0.42 * sin(t * 9.0 + f32(i) * 2.1 + s); let legs = max(abs(abs(q.x) - 0.55 - 0.32 * reach) / 0.34 - 1.0, abs(abs(q.y) - 0.17) / 0.07 - 1.0);
      dark = max(dark, 1.0 - smoothstep(-soft, soft * 1.6, min(min(body, neck), legs) * 0.4));
    }
  }
  let sway = 0.25 * sin(t * 1.1 - 3.2); let b = vec2f(x + 13.6, y - sway);
  let box = max(abs(b.x) / 1.55, abs(b.y) / 0.66) - 1.0; let runner = max(abs(b.x - 0.25) / 1.95, abs(abs(b.y) - 0.6) / 0.07) - 1.0;
  dark = max(dark, 1.0 - smoothstep(-soft, soft * 1.6, min(box, runner) * 0.6));
  let line = (1.0 - smoothstep(0.03, 0.03 + soft, abs(y - sway * clamp(-x / 13.0, 0.0, 1.0)))) * step(x, 1.0) * step(-12.0, x) * 0.3;
  dark = max(dark, line);
  let nose = length(vec2f(x - 1.5 - 0.18 * sin(t * 7.0), y + 0.35));
  let red = exp(-nose * nose * 7.0) + 0.12 * exp(-nose * 1.1);
  return vec2f(clamp(dark, 0.0, 1.0), red) * way.w;
}`);

/** Sends it over, now and then or when asked. */
export class Omen {
  readonly at = uniform(new Vector3());
  /** Which way it goes in x and y, and in w how much of it there is. */
  readonly way = uniform(new Vector4(1, 0, 0, 0));
  onPass: (from: { x: number; y: number; z: number }, seconds: number) => void = () => {};
  private age = -1;

  /** Across the sky ahead of whoever looks that way. */
  pass(eye: Vector3, yaw: number): void {
    if (this.age >= 0) return;
    this.age = 0;
    const side = Math.random() < 0.5 ? 1 : -1, a = yaw + side * (1.25 + 0.3 * Math.random()), dx = -Math.sin(a), dz = -Math.cos(a), far = (SPEED * LASTS) / 2;
    // It goes by some way in front, so that it is seen against the sky and not straight overhead.
    const cx = eye.x - Math.sin(yaw) * 58, cz = eye.z - Math.cos(yaw) * 58;
    this.way.value.set(dx, dz, 0, 0);
    this.at.value.set(cx - dx * far, 0, cz - dz * far);
    this.onPass({ x: this.at.value.x, y: HIGH, z: this.at.value.z }, LASTS);
  }
  shift(x: number, z: number): void { this.at.value.x += x; this.at.value.z += z; }

  update(dt: number): void {
    if (this.age < 0) return;
    this.age += dt;
    const { at, way } = this;
    at.value.x += way.value.x * SPEED * dt; at.value.z += way.value.y * SPEED * dt;
    const u = this.age / LASTS, ease = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
    way.value.w = ease(u * 5) * ease((1 - u) * 5);
    if (u >= 1) { this.age = -1; way.value.w = 0; }
  }
}
