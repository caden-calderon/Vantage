import { shader } from '../core/shader';
import { mist } from './breath';
import { DISTANCE } from './haze';

/** Film, not sums: bright colour stays itself until it is far too bright, then burns out from the middle. Blacks go down but keep their blue. */
const tone = shader<'vec3'>(`
fn tone(light: vec3f) -> vec3f {
  let m = max(max(light.r, light.g), max(light.b, 1e-6));
  let curve = (m * (1.0 + m * 0.035)) / (m + 0.62);
  // Each channel on its own, as film does it: that is what turns the heart of a red bulb orange, then cream.
  let apart = (light * (1.0 + light * 0.035)) / (light + 0.62);
  let burn = smoothstep(2.5, 28.0, m);
  let x = mix(light / m * curve, apart, 0.3 + 0.6 * burn);
  // A short toe.
  let y = x * x * (1.0 / (x + 0.018)) * 1.018;
  return pow(clamp(y, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}`);

const hash = shader<'float'>(`
fn hash(p: vec2f, frame: f32) -> f32 {
  return fract(sin(dot(p + fract(frame * 0.61803) * 311.0, vec2f(12.9898, 78.233))) * 43758.5453);
}`);

/**
 * The last thing before the screen: glow round the lamps, exposure, film curve, and one of two ways of seeing. Eyes: clear in the middle, softer and dimmer toward the brow, no grain to speak of.
 */
export const develop = shader(`
fn develop(uv: vec2f, pixel: vec2f, hdr: texture_2d<f32>, smp: sampler, halo: texture_2d<f32>, solid: texture_2d<f32>, exposure: f32, frame: f32, look: f32, state: texture_2d<f32>,
  eye: vec3f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, night: vec3f, feet: vec3f, t: f32, b0: vec4f, b1: vec4f, b2: vec4f, b3: vec4f, thickness: vec4f, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  let size = vec2f(textureDimensions(hdr));
  let c = uv - 0.5; let r2 = dot(c, c) * 2.0;
  let q = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) * lens;
  let v = normalize(ahead + right * q.x + up * q.y);
  let d = min(80.0, -log(max(textureSampleLevel(solid, smp, uv, 0.0).a, 0.0001)) / ${DISTANCE});
  let gain = exposure * exp(textureLoad(state, vec2i(0), 0).x);
  var x = textureSampleLevel(hdr, smp, uv, 0.0).rgb;
  let soft = 2.3 * smoothstep(0.34, 0.95, r2);
  if (soft > 0.15) {
    var sum = x;
    for (var i = 0; i < 6; i++) {
      let a = f32(i) * 1.0472 + 0.4;
      sum += textureSampleLevel(hdr, smp, uv + vec2f(cos(a), sin(a)) * soft * select(1.0, 0.55, i % 2 == 0) / size, 0.0).rgb;
    }
    x = sum / 7.0;
  }
  // Your own body stands between the snow at your feet and some of the light.
  if (d < 4.0) {
    let g = eye + v * d - feet;
    x *= 1.0 - 0.3 * exp(-dot(g.xz, g.xz) * 2.6) * (1.0 - smoothstep(0.1, 0.5, abs(g.y)));
  }
  let fog = mist(v, eye, night, b0, b1, b2, b3, thickness, t, sodium, air3, mains, smooth_, cloud, cloudS);
  x = x * (1.0 - fog.a) + fog.rgb;
  let glow = textureSampleLevel(halo, smp, uv, 0.0).rgb * 0.3;
  x = mix(x, glow, 0.12) * gain * (1.0 - 0.35 * dot(c, c));
  // Brow, hood and cheeks: never quite seen, only darker there.
  let rim = c * vec2f(1.0, 1.1) - vec2f(0.0, 0.04);
  x = tone(x * (1.0 - 0.3 * smoothstep(0.3, 0.95, dot(rim, rim) * 2.0)));
  return vec4f(x + (hash(pixel, frame) + hash(pixel + 37.0, frame) - 1.0) * 0.008, 1.0);
}`, [tone, hash, mist]);
