import { WRAP } from './layout';
import { shader } from '../../core/shader';
import { TILE } from './flurry';
import { airLight, glowAt, lowSky } from './light';
import { ink, ink4, moodAt, tint } from './moods';
import { awake } from './strange';
import { cloudGlow } from './storm';
import { curtains } from './weather';

const REACH = 170;
/** Metres between the sheets far snow is drawn on. Divides WRAP. */
const SHEET = 6;

/** Light gathered along each ray: glow, how clear the air is, the distance it was marched to, and which mood most of the glow has, times the glow. */
export const march = (steps: number) => shader(`
fn march(uv: vec2f, pixel: vec2f, clear: f32, eye: vec3f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, air: vec3f, drift: vec3f, frame: f32, stage: f32, wave: vec3f, wake: vec3f, above: f32, inks: texture_2d<f32>, inkS: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  let q = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) * lens;
  let v = normalize(ahead + right * q.x + up * q.y);
  let far = min(${REACH.toFixed(1)}, -log(max(clear, 0.0001)) / 0.02);
  let jitter = fract(52.9829189 * fract(dot(pixel + 5.588238 * (frame % 8.0), vec2f(0.06711056, 0.00583715))));
  var seen = 1.0;
  var glow = 0.0;
  // Colours change along a ray only from one mood toward the next, so their mean says it all.
  var mood = 0.0;
  // A short way needs fewer steps to be as well covered as a long one.
  let N = clamp(i32(ceil(${steps.toFixed(1)} * pow(far / ${REACH.toFixed(1)}, 0.4))), 5, ${steps});
  for (var i = 0; i < N; i++) {
    let u = (f32(i) + jitter) / f32(N);
    let d = far * u * u;
    let p = eye + v * d;
    let a = 1.0 - exp(-air.x * curtains(p, drift, d, cloud, cloudS) * 2.0 * far * u / f32(N));
    let here = moodAt(p.z, stage, wave);
    var bright = glowAt(p, v, air, ink4(here, ${ink('glow')}, inks, inkS), ink4(here, ${ink('air')}, inks, inkS).a);
    if (above > 0.0) { bright += airLight(vec3f(p.x, 2.0 * above - p.y, p.z), v * vec3f(1.0, -1.0, 1.0), air); }
    let lit = seen * a * bright * awake(p.z, wake);
    glow += lit; mood += lit * here;
    seen *= 1.0 - a;
  }
  return vec4f(glow, seen, far, mood);
}`, [airLight, awake, curtains, glowAt, ink4, moodAt]);

/**
 * Snow too far and too dense for single flakes: sheets of it hung across the ray at fixed places in the wind, along
 * and across the bridge, so it slides past with true parallax. With distance the streaks blur into plain haze.
 */
const veils = shader<'vec2'>(`
fn veils(eye: vec3f, v: vec3f, far: f32, pixel: f32, drift: vec3f, air: vec3f, stage: f32, wave: vec3f, wake: vec3f, inks: texture_2d<f32>, inkS: sampler, tile: texture_2d<f32>, tileS: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> vec2f {
  if (far < 8.0) { return vec2f(0.0); }
  let flat = max(v.x * v.x + v.z * v.z, 0.1);
  var sum = vec2f(0.0);
  for (var axis = 0; axis < 2; axis++) {
    let along = axis == 1;
    let vn = select(v.z, v.x, along);
    let share = smoothstep(0.04, 0.96, vn * vn / flat);
    if (share < 0.01) { continue; }
    let speed = abs(vn); let way = sign(vn);
    let blown = select(drift.z, drift.x, along) * 0.95;
    let start = select(eye.z, eye.x, along) - blown;
    let first = floor(start * way / ${SHEET.toFixed(1)} + 8.0 * speed / ${SHEET.toFixed(1)}) + 1.0;
    for (var i = 0; i < 9; i++) {
      let k = (first + f32(i)) * way;
      let d = (k * ${SHEET.toFixed(1)} - start) / vn;
      if (d > min(far, 62.0)) { break; }
      let p = eye + v * d;
      let id = fract(vec3f(k - ${(WRAP / SHEET).toFixed(1)} * floor(k / ${(WRAP / SHEET).toFixed(1)})) * vec3f(0.6180, 0.7549, 0.5698) + f32(axis) * 0.37);
      let q = (select(p.xy, p.zy, along) - select(drift.xy, drift.zy, along) * (0.85 + 0.3 * id.z)) / ${TILE.toFixed(1)} + id.xy * 13.0;
      let level = log2(max(1.0, d * pixel * ${(1024 / TILE).toFixed(1)} / sqrt(speed))) - 0.6;
      let both = textureSampleLevel(tile, tileS, q, level);
      let s = select(both.x, both.y, along);
      if (s < 0.012) { continue; } // mostly gaps between flakes
      let window = smoothstep(8.0, 16.0, d) * (1.0 - smoothstep(38.0, 62.0, d));
      let here = moodAt(p.z, stage, wave);
      sum += vec2f(1.0, here) * share / max(speed, 0.35) * window * s * curtains(p, drift, d, cloud, cloudS) * glowAt(p, v, air, ink4(here, ${ink('glow')}, inks, inkS), ink4(here, ${ink('air')}, inks, inkS).a) * awake(p.z, wake) * exp(-air.x * d);
    }
  }
  return sum;
}`, [awake, curtains, glowAt, ink4, moodAt]);

/** Solids seen through the air, and far snow. The flakes are drawn over this. */
export const compose = shader(`
fn compose(uv: vec2f, solid: vec4f, fog: texture_2d<f32>, stage: f32, wave: vec3f, wake: vec3f, inks: texture_2d<f32>, inkS: sampler, power: f32, eye: vec3f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, pixels: vec2f, air: vec3f, drift: vec3f, snow: vec4f, flash: vec3f, toward: vec3f, tile: texture_2d<f32>, tileS: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  let size = vec2f(textureDimensions(fog));
  let far = min(${REACH.toFixed(1)}, -log(max(solid.a, 0.0001)) / 0.02);
  let c = uv * size - 0.5;
  let base = floor(c + 0.5);
  var sum = vec3f(0.0); var total = 0.0;
  // Wide enough to average the march's dither; far less weight across a depth edge.
  let strict = 900.0 / (max(far, 1.0) * max(far, 1.0));
  for (var y = -2; y <= 2; y++) {
    let v0 = base.y + f32(y) - c.y; let row = exp(-0.38 * v0 * v0);
    for (var x = -2; x <= 2; x++) {
      let s = textureLoad(fog, vec2i(clamp(base + vec2f(f32(x), f32(y)), vec2f(0.0), size - 1.0)), 0);
      let u0 = base.x + f32(x) - c.x; let gap = s.z - far;
      let w = row * exp(-0.38 * u0 * u0) / (1.0 + strict * gap * gap) + 1e-5;
      sum += s.xyw * w; total += w;
    }
  }
  let haze = sum / total;
  let q = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) * lens;
  let v = normalize(ahead + right * q.x + up * q.y);
  let veil = snow.z * veils(eye, v, far, lens.y / pixels.y, drift, air * vec3f(1.0, 0.7, 0.2), stage, wave, wake, inks, inkS, tile, tileS, cloud, cloudS);
  let lit = vec2f(haze.x, haze.z) + veil;
  let here = lit.y / max(lit.x, 1e-6);
  var hue = tint(here, ${ink('air')}, inks, inkS);
  // A low sky is another colour away from where it is brightest.
  let sides = ink4(here, ${ink('glow')}, inks, inkS).yz;
  if (sides.x + sides.y > 0.0) {
    let low = (sides.x * lowSky(v, 1.0) + sides.y * lowSky(v, -1.0)) / (sides.x + sides.y);
    hue = mix(tint(here, ${ink('away')}, inks, inkS), hue, smoothstep(0.08, 0.6, low));
  }
  var sum3 = solid.rgb * haze.y + hue * power * lit.x;
  if (flash.b > 0.0) { sum3 += cloudGlow(v, haze.y, smoothstep(0.045, 0.034, solid.a), flash, toward, cloud, cloudS) + flash * veil.x * 0.5; }
  return vec4f(sum3, 1.0);
}`, [cloudGlow, ink4, lowSky, veils, tint]);
