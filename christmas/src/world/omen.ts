import { Vector3, Vector4 } from 'three/webgpu';
import { uniform } from 'three/tsl';
import { shader } from '../core/shader';

/** Metres up, metres a second, and how long it is in sight. */
const HIGH = 33, SPEED = 12, LASTS = 17;
/** How much larger than life. Nobody can tell against a cloud, and a wide view makes everything far away small. */
const LARGE = 1.9;
/** Metres off, over the ground. */
const AWAY = 44;

/**
 * Something passes over, far up in the snow. It is never drawn: it is where the clouds' own glow is missing, a line of small shapes that seem to run and a larger one behind them, seen from the side,
 * with one dull red point at the front. x: how much of the sky it takes away, y: the red.
 */
export const omen = shader<'vec2'>(`
fn omen(eye: vec3f, v: vec3f, at: vec3f, way: vec4f, t: f32) -> vec2f {
  if (way.w <= 0.0 || v.y < 0.08) { return vec2f(0.0); }
  // Seen from the side: on the upright sheet of air it flies along.
  let side = vec2f(-way.y, way.x); let toward = dot(v.xz, side); let gap = dot(at.xz - eye.xz, side);
  if (toward * gap <= 0.0) { return vec2f(0.0); }
  let d = gap / toward; let hit = eye + v * d; let x = dot(hit.xz - at.xz, way.xy) / ${LARGE.toFixed(2)};
  // The whole line rides up and down as one long wave runs back through it.
  let y = (hit.y - at.y) / ${LARGE.toFixed(2)} - 0.55 * sin(x * 0.21 + t * 0.9);
  if (abs(y) > 4.0 || x > 4.0 || x < -21.0) { return vec2f(0.0); }
  // Softer the more snow there is between.
  let soft = 0.1 + d * 0.0018;
  var near_ = 9.0;
  for (var i = 0; i < 5; i++) {
    let run = t * 7.4 + f32(i) * 1.7; let q = vec2f(x + 2.35 * f32(i) - 0.12 * sin(run), y - 0.14 * sin(run + 0.6) - 0.1 * f32(i % 2));
    let body = (length(q / vec2f(0.82, 0.3)) - 1.0) * 0.3;
    let neck = length(q - vec2f(0.78, 0.32) - vec2f(0.22, 0.34) * clamp(dot(q - vec2f(0.78, 0.32), vec2f(0.22, 0.34)) / 0.164, 0.0, 1.0)) - 0.13;
    let head = (length((q - vec2f(1.2, 0.7)) / vec2f(0.26, 0.12)) - 1.0) * 0.12;
    // Antlers are only a smudge at this distance.
    let horn = length(q - vec2f(0.92, 1.05)) - 0.12;
    near_ = min(near_, min(min(body, neck), min(head, horn)));
    for (var l = 0; l < 4; l++) {
      let hip = vec2f(select(-0.58, 0.55, l < 2) + 0.07 * f32(l % 2), -0.16); let a = 0.95 * sin(run + f32(l % 2) * 0.7 + select(2.6, 0.0, l < 2));
      let foot = vec2f(sin(a), -cos(a)) * 0.82; let k = clamp(dot(q - hip, foot) / dot(foot, foot), 0.0, 1.0);
      near_ = min(near_, length(q - hip - foot * k) - 0.055);
    }
  }
  let b = vec2f(x + 14.6, y + 0.1 - 0.05 * sin(t * 2.3));
  let tub = max(abs(b.x + 0.1) - 1.15 - 0.25 * b.y, abs(b.y) - 0.42); let curl = abs(length(b - vec2f(1.35, 0.0)) - 0.42) - 0.06;
  let runner = max(abs(b.x - 0.1) - 1.75, abs(b.y + 0.78) - 0.05);
  // Whoever sits in it, and what is heaped up behind.
  let who = length((b - vec2f(0.25, 0.85)) / vec2f(0.42, 0.62)) * 0.5 - 0.5; let heap = length((b - vec2f(-0.8, 0.75)) / vec2f(0.72, 0.6)) * 0.62 - 0.62;
  near_ = min(near_, min(min(tub, curl), min(runner, min(who, heap))));
  let line = max(abs(y - 0.12) - 0.02, max(x - 0.4, -13.2 - x));
  var dark = max(1.0 - smoothstep(-soft, soft, near_), 0.4 * (1.0 - smoothstep(0.0, soft, line)));
  let nose = length(vec2f(x - 1.45 + 0.12 * sin(t * 7.4), y - 0.7));
  let red = exp(-nose * nose * 9.0) + 0.1 * exp(-nose * 1.4);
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
    const side = Math.random() < 0.5 ? 1 : -1, a = yaw + side * (1.4 + 0.25 * Math.random()), dx = -Math.sin(a), dz = -Math.cos(a), far = (SPEED * LASTS) / 2;
    // It goes by some way in front, so that it is seen against the sky and not straight overhead.
    const cx = eye.x - Math.sin(yaw) * AWAY, cz = eye.z - Math.cos(yaw) * AWAY;
    this.way.value.set(dx, dz, 0, 0);
    this.at.value.set(cx - dx * far, HIGH, cz - dz * far);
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
