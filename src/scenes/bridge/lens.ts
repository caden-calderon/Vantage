import { shader } from '../../core/shader';
import { mist } from './breath';

/** One curve for the strongest channel, so amber stays amber through the haze; only the lamps burn out to cream. */
const tone = shader<'vec3'>(`
fn tone(light: vec3f, burn: vec3f, shade: vec3f) -> vec3f {
  let m = max(max(light.r, light.g), max(light.b, 1e-5));
  let e = pow(m, 1.42);
  let mid = e / (e + 0.4);
  // A toe that lets shade go black and leaves lit snow alone, and a shoulder steep enough for lamps to burn.
  let low = mid * mix(0.5, 1.0, smoothstep(0.0, 0.1, mid));
  let y = low + 0.5 * low * (1.0 - low) * smoothstep(0.55, 0.9, low);
  // What is white hot and leans to blue is lightning: that burns out to white in any mood.
  let hot = mix(burn, vec3f(1.0), smoothstep(0.95, 1.1, light.b / max(light.r, 1e-5)) * smoothstep(0.9, 1.0, light.b / m));
  let x = mix(light / m * y * mix(shade, vec3f(1.0), smoothstep(0.0, 0.25, y)), hot * y, 0.95 * y * y * y * y);
  return pow(clamp(x, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
}`);

const hash = shader<'float'>(`
fn hash(p: vec2f, frame: f32) -> f32 {
  return fract(sin(dot(p + fract(frame * 0.61803) * 311.0, vec2f(12.9898, 78.233))) * 43758.5453);
}`);

/**
 * The last thing before the screen: glow round the lamps, exposure, film curve, colour, and one of two ways of seeing.
 * Eyes: clear in the middle, softer and dimmer towards the brow, no grain to speak of. Video: a phone's small lens and
 * sensor, with a slow shutter, bent edges, burnt-out lamps and shadows its noise reduction has smeared.
 */
export const develop = shader(`
fn develop(uv: vec2f, pixel: vec2f, hdr: texture_2d<f32>, smp: sampler, halo: texture_2d<f32>, solid: texture_2d<f32>, exposure: f32, frame: f32, look: f32, state: texture_2d<f32>,
  eye: vec3f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, moved: vec3f, right0: vec3f, up0: vec3f, ahead0: vec3f, feet: vec3f, glowing: vec3f, lit: vec4f, burn: vec3f, shade: vec3f, power: f32, air: vec3f, t: f32,
  b0: vec4f, b1: vec4f, b2: vec4f, b3: vec4f, thickness: vec4f, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  let size = vec2f(textureDimensions(hdr));
  let video = look > 0.5;
  let c = uv - 0.5;
  let r2 = dot(c, c) * 2.0; // 1 in the corners
  var at = uv;
  // The corners stay where they are, so nothing outside the drawn frame is asked for.
  if (video) { at = 0.5 + c * (1.0 + 0.055 * r2) / 1.055; }

  let q = vec2f(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0) * lens;
  let v = normalize(ahead + right * q.x + up * q.y);
  let d = min(80.0, -log(max(textureSampleLevel(solid, smp, at, 0.0).a, 0.0001)) / 0.02);
  let gain = exposure * exp(textureLoad(state, vec2i(0), 0).x);

  let middle = textureSampleLevel(hdr, smp, at, 0.0).rgb;
  var x = middle;
  if (video) {
    // Where this was in the frame when the shutter opened. The sensor also reads top to bottom, so pans lean a little.
    let p = v * d + moved;
    let w = max(dot(p, ahead0), 0.05);
    let q0 = vec2f(dot(p, right0), dot(p, up0)) / w / lens;
    var smear = clamp((vec2f(q0.x * 0.5 + 0.5, 0.5 - q0.y * 0.5) - at), vec2f(-0.06), vec2f(0.06));
    let start = at + smear * (c.y * 0.5);
    let long = length(smear * size);
    let dark = 1.0 - smoothstep(0.05, 0.5, middle.g * gain);
    let soft = 0.75 + 1.5 * r2 * r2 + 1.1 * dark;
    // Noise reduction: neighbours that nearly agree are taken for the same thing. Where the picture moves the blur is honest.
    let keen = 26.0 * (1.0 - 0.72 * dark) * exp(-long * long * 0.12);
    // Uneven spacing from pixel to pixel, or a fast pan would show a row of ghosts.
    let jitter = fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))) + frame * 0.618);
    let taps = select(8, 18, long > 9.0); let n = f32(taps);
    var sum = middle; var total = 1.0;
    for (var i = 0; i < taps; i++) {
      let a = f32(i) * 2.39996 + 0.6;
      let o = vec2f(cos(a), sin(a)) * soft * sqrt((f32(i) + 0.5) / n) * 1.4;
      let s = textureSampleLevel(hdr, smp, start + o / size + smear * ((f32(i) + jitter) / n - 0.5), 0.0).rgb;
      let gap = (s.g - middle.g) / (0.5 * (s.g + middle.g) + 0.02 / gain);
      let agree = 1.0 / (1.0 + keen * gap * gap);
      sum += s * agree; total += agree;
    }
    x = sum / total;
  } else {
    let soft = 2.3 * smoothstep(0.34, 0.95, r2);
    if (soft > 0.15) {
      var sum = middle;
      for (var i = 0; i < 6; i++) {
        let a = f32(i) * 1.0472 + 0.4;
        sum += textureSampleLevel(hdr, smp, at + vec2f(cos(a), sin(a)) * soft * select(1.0, 0.55, i % 2 == 0) / size, 0.0).rgb;
      }
      x = sum / 7.0;
    }
  }

  // Your own body stands between the snow at your feet and some of the glowing air.
  if (d < 4.0) {
    let g = eye + v * d - feet;
    x *= 1.0 - 0.34 * exp(-dot(g.xz, g.xz) * 2.6) * (1.0 - smoothstep(0.1, 0.5, abs(g.y)));
  }
  let fog = mist(v, eye, air, b0, b1, b2, b3, thickness * select(1.0, 0.6, video), lit, t, cloud, cloudS);
  x = x * (1.0 - fog.y) + glowing * power * fog.x;

  let glow = textureSampleLevel(halo, smp, at, 0.0).rgb * 0.3;
  x = mix(x, glow, select(0.13, 0.19, video)) * gain * (1.0 - 0.4 * dot(c, c));
  if (video) {
    x = tone(x, burn, shade);
    // A small sensor: blacks sink, and the brightest parts are simply gone.
    x = (x - 0.028) * 1.075;
    x += (burn + (1.0 - burn) * 0.25) * 0.35 * smoothstep(0.82, 0.98, max(x.r, max(x.g, x.b)));
    let l = dot(x, vec3f(0.2126, 0.7152, 0.0722));
    // What noise is left is blotchy, and slower than the frames.
    let n = hash(floor(pixel / 2.0), floor(frame / 2.0)) + hash(floor(pixel / 3.0) + 71.0, floor(frame / 2.0)) - 1.0;
    let fine = hash(pixel, frame) - 0.5;
    return vec4f(clamp(x, vec3f(0.0), vec3f(1.0)) + (n * 0.009 + fine * 0.008) * (1.0 - 0.7 * l), 1.0);
  }
  // Brow, hood and cheeks: never quite seen, only darker there.
  let rim = c * vec2f(1.0, 1.1) - vec2f(0.0, 0.04);
  x = tone(x * (1.0 - 0.3 * smoothstep(0.3, 0.95, dot(rim, rim) * 2.0)), burn, shade);
  return vec4f(x + (hash(pixel, frame) + hash(pixel + 37.0, frame) - 1.0) * 0.008, 1.0);
}`, [tone, hash, mist]);
