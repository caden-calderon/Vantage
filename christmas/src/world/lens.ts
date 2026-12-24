import { shader } from '../core/shader';
import { mist } from './breath';
import { play } from './camcorder';
import { DISTANCE } from './haze';

/** How fast shade goes to black, and how much light makes half of white. */
const STEEP = 1.55, HALF = 0.5;
/** Below this much light, against white, colour starts to go and the eye sees by its other cells: blue, and blind to red. */
const DUSK = 0.36;

/**
 * Eyes at night, then film. In the dark the dim red of lamplit air is not seen and what is left turns blue, which is why night is. The strongest channel sets how bright a thing is, so a red bulb stays
 * red and an amber one amber; only what is far too bright runs over into the other channels, as film does it: orange, then cream, from the middle out.
 */
const tone = shader<'vec3'>(`
fn tone(light: vec3f) -> vec3f {
  // Used to lamplight: not all the way, or it would be noon.
  let lamp = light * vec3f(0.78, 1.03, 1.44);
  let least = max(lamp.r, max(lamp.g, lamp.b));
  let rods = 0.94 * (1.0 - smoothstep(0.06, ${DUSK}, least));
  let x = max(mix(lamp, dot(lamp, vec3f(0.03, 0.55, 0.42)) * vec3f(0.275, 0.6, 1.3), rods), vec3f(0.0));
  let m = max(max(x.r, x.g), max(x.b, 1e-6));
  let e = pow(m, ${STEEP}); let own = pow(x, vec3f(${STEEP}));
  let whole = x / m * (e / (e + ${HALF})); let apart = own / (own + ${HALF});
  return pow(clamp(mix(whole, apart, 0.22 + 0.58 * smoothstep(3.0, 40.0, m)), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}`);

const hash = shader<'float'>(`
fn hash(p: vec2f, frame: f32) -> f32 {
  return fract(sin(dot(p + fract(frame * 0.61803) * 311.0, vec2f(12.9898, 78.233))) * 43758.5453);
}`);

/**
 * The last thing before the screen: glow round the lamps, exposure, film curve, and one of two ways of seeing. Eyes: clear in the middle, softer and dimmer toward the brow, no grain to speak of.
 */
export const develop = shader(`
fn develop(uv: vec2f, pixel: vec2f, hdr: texture_2d<f32>, smp: sampler, halo: texture_2d<f32>, solid: texture_2d<f32>, exposure: f32, frame: f32, look: f32, wide: f32, state: texture_2d<f32>,
  eye: vec3f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, night: vec3f, feet: vec3f, t: f32, b0: vec4f, b1: vec4f, b2: vec4f, b3: vec4f, thickness: vec4f, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler, cloud: texture_3d<f32>, cloudS: sampler, even: texture_2d<f32>, uneven: texture_2d<f32>, tape: sampler) -> vec4f {
  if (look > 0.5) { return vec4f(play(uv, vec2f(textureDimensions(hdr)), lens, wide, even, uneven, tape), 1.0); }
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
  // Light strays inside any eye: over a wide disc from every lamp, and round the very brightest a small red halo, as film gives them, where it went through and came back.
  let stray = textureSampleLevel(halo, smp, uv, 0.0).rgb * 0.3333 * gain;
  x = x * gain * 0.9 + stray * 0.1 + max(stray - 0.25, vec3f(0.0)) * 0.075;
  let far = max(max(stray.r, max(stray.g, stray.b)) - 1.2, 0.0);
  x += 0.1 * far / (1.0 + 0.25 * far) * vec3f(1.0, 0.22, 0.06);
  // Brow, hood and cheeks: never quite seen, only darker there.
  let rim = c * vec2f(1.0, 1.1) - vec2f(0.0, 0.04);
  x = tone(x * (1.0 - 0.4 * dot(c, c)) * (1.0 - 0.22 * smoothstep(0.3, 0.95, dot(rim, rim) * 2.0)));
  return vec4f(x + (hash(pixel, frame) + hash(pixel + 37.0, frame) - 1.0) * 0.008, 1.0);
}`, [tone, hash, mist, play]);
