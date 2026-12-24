import { shader } from '../core/shader';
import { TILE } from './flurry';
import { D, W } from './layout';
import { airAt, heaven } from './light';
import { curtains } from './weather';

/** Metres a ray is followed: past it nothing comes through but bulbs. */
const FAR = 150;
/** Metres between the sheets far snow is drawn on: whole numbers of them in the tile both ways. */
const SHEET = 8;

/** Distance as the solids keep it, in alpha. */
export const DISTANCE = 0.02;

/** Light gathered along each ray, and in alpha the distance it was followed to. What is left of the light from behind follows from that. */
export const march = (steps: number) => shader(`
fn march(uv: vec2f, pixel: vec2f, clear: f32, eye: vec3f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, air: vec3f, night: vec3f, drift: vec3f, frame: f32, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  let q = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) * lens;
  let v = normalize(ahead + right * q.x + up * q.y);
  let far = min(${FAR.toFixed(1)}, -log(max(clear, 0.0001)) / ${DISTANCE});
  let jitter = fract(52.9829189 * fract(dot(pixel + 5.588238 * (frame % 8.0), vec2f(0.06711056, 0.00583715))));
  var seen = 1.0;
  var glow = vec3f(0.0);
  let N = clamp(i32(ceil(${steps.toFixed(1)} * pow(far / ${FAR.toFixed(1)}, 0.4))), 5, ${steps});
  let sky = heaven(v, night);
  for (var i = 0; i < N; i++) {
    let u = (f32(i) + jitter) / f32(N);
    let d = far * u * u;
    let p = eye + v * d;
    let a = 1.0 - exp(-air.x * curtains(p, drift, d, cloud, cloudS) * 2.0 * far * u / f32(N));
    // What passes a spot from all round is sent on evenly, and a little more of it by way of other snow.
    glow += seen * a * (airAt(p, sodium, air3, mains, smooth_) * 0.055 + sky * air.z);
    seen *= 1.0 - a;
  }
  return vec4f(glow, far);
}`, [airAt, curtains, heaven]);

/**
 * Snow too far and too dense for single flakes: sheets of it hung across the ray at fixed places in the wind, along both axes of the world, so it slides past with true parallax.
 * With distance the streaks blur into plain haze.
 */
const veils = shader<'vec3'>(`
fn veils(eye: vec3f, v: vec3f, far: f32, pixel: f32, drift: vec3f, air: vec3f, night: vec3f, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler, tile: texture_2d<f32>, tileS: sampler, cloud: texture_3d<f32>, cloudS: sampler) -> vec3f {
  if (far < 8.0) { return vec3f(0.0); }
  let flat = max(v.x * v.x + v.z * v.z, 0.1);
  let sky = heaven(v, night);
  var sum = vec3f(0.0);
  for (var axis = 0; axis < 2; axis++) {
    let along = axis == 1;
    let vn = select(v.z, v.x, along);
    let share = smoothstep(0.04, 0.96, vn * vn / flat);
    if (share < 0.01) { continue; }
    let speed = abs(vn); let way = sign(vn); let round_ = select(${(D / SHEET).toFixed(1)}, ${(W / SHEET).toFixed(1)}, along);
    let blown = select(drift.z, drift.x, along) * 0.95;
    let start = select(eye.z, eye.x, along) - blown;
    let first = floor(start * way / ${SHEET.toFixed(1)} + 8.0 * speed / ${SHEET.toFixed(1)}) + 1.0;
    for (var i = 0; i < 7; i++) {
      let k = (first + f32(i)) * way;
      let d = (k * ${SHEET.toFixed(1)} - start) / vn;
      if (d > min(far, 62.0)) { break; }
      let p = eye + v * d;
      let id = fract(vec3f(k - round_ * floor(k / round_)) * vec3f(0.6180, 0.7549, 0.5698) + f32(axis) * 0.37);
      let q = (select(p.xy, p.zy, along) - select(drift.xy, drift.zy, along) * (0.85 + 0.3 * id.z)) / ${TILE.toFixed(1)} + id.xy * 13.0;
      let level = log2(max(1.0, d * pixel * ${(1024 / TILE).toFixed(1)} / sqrt(speed))) - 0.6;
      let both = textureSampleLevel(tile, tileS, q, level);
      let s = select(both.x, both.y, along);
      if (s < 0.012) { continue; } // mostly gaps between flakes
      let window = smoothstep(8.0, 16.0, d) * (1.0 - smoothstep(38.0, 62.0, d));
      sum += share / max(speed, 0.35) * window * s * curtains(p, drift, d, cloud, cloudS) * (airAt(p, sodium, air3, mains, smooth_) * 0.055 + sky * air.z) * exp(-air.x * d);
    }
  }
  return sum;
}`, [airAt, curtains, heaven]);

/** Solids seen through the air, the sky where there are none, and far snow. The flakes are drawn over this. */
export const compose = shader(`
fn compose(uv: vec2f, solid: vec4f, fog: texture_2d<f32>, eye: vec3f, right: vec3f, up: vec3f, ahead: vec3f, lens: vec2f, pixels: vec2f, air: vec3f, night: vec3f, drift: vec3f, snow: vec4f, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler, tile: texture_2d<f32>, tileS: sampler, omenLead: vec4f, omenLamp: vec4f, t: f32, cloud: texture_3d<f32>, cloudS: sampler) -> vec4f {
  let size = vec2f(textureDimensions(fog));
  let far = min(${FAR.toFixed(1)}, -log(max(solid.a, 0.0001)) / ${DISTANCE});
  let c = uv * size - 0.5;
  let base = floor(c + 0.5);
  var sum = vec3f(0.0); var total = 0.0;
  // Wide enough to average the march's dither; far less weight across a depth edge.
  let strict = 900.0 / (max(far, 1.0) * max(far, 1.0));
  for (var y = -2; y <= 2; y++) {
    let v0 = base.y + f32(y) - c.y; let row = exp(-0.38 * v0 * v0);
    for (var x = -2; x <= 2; x++) {
      let s = textureLoad(fog, vec2i(clamp(base + vec2f(f32(x), f32(y)), vec2f(0.0), size - 1.0)), 0);
      let u0 = base.x + f32(x) - c.x; let gap = s.a - far;
      let w = row * exp(-0.38 * u0 * u0) / (1.0 + strict * gap * gap) + 1e-5;
      sum += s.rgb * w; total += w;
    }
  }
  let q = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) * lens;
  let v = normalize(ahead + right * q.x + up * q.y);
  // Alpha is averaged over an edge as the picture is: what is open sky there is the share that is missing.
  let open = smoothstep(${Math.exp(-DISTANCE * 120).toFixed(5)}, ${Math.exp(-DISTANCE * FAR).toFixed(5)}, solid.a);
  let behind = solid.rgb + heaven(v, night) * open;
  let veil = snow.z * veils(eye, v, far, lens.y / pixels.y, drift, air, night, sodium, air3, mains, smooth_, tile, tileS, cloud, cloudS);
  var seen = behind * exp(-air.x * far) + sum / total;
  // Two small lights that pass over far up, one dull red, one a lantern's: too small to be drawn, and too far to be sure of.
  if (omenLead.w > 0.0) {
    let a = length(v - normalize(omenLead.xyz - eye)); let b = length(v - normalize(omenLamp.xyz - eye)); let thin = 0.0009 + lens.y / pixels.y;
    let past = 1.0 - smoothstep(0.252, 0.278, solid.a);
    seen += past * omenLead.w * (vec3f(1.0, 0.05, 0.02) * 0.004 * exp(-a * a / (thin * thin)) + vec3f(1.0, 0.45, 0.13) * 0.007 * exp(-b * b / (thin * thin)));
  }
  return vec4f(seen + veil, 1.0);
}`, [heaven, veils]);
