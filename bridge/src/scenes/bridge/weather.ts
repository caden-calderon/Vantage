import { shader } from '../../core/shader';
import { HALF_WIDTH, RAIL_TOP, WRAP } from './layout';
import { deckH } from './light';

const wave = (n: number) => ((2 * Math.PI * n) / WRAP).toFixed(6);

/** How thick the snow is here, 1 on average: slow curtains, slanted the way it falls and carried by the wind. Shared by haze and flakes. */
export const curtains = shader<'float'>(`
fn curtains(p: vec3f, drift: vec3f, d: f32, cloud: texture_3d<f32>, cloudS: sampler) -> f32 {
  var q = p - drift * 0.9;
  q.x += q.y * 0.55; q.z -= q.y * 0.6;
  let wide = textureSampleLevel(cloud, cloudS, q * vec3f(0.02, 0.011, 0.02), 0.0).x;
  var thick = 1.0 + 1.7 * (wide - 0.5);
  if (d < 50.0) { thick += 1.2 * (1.0 - d * 0.02) * (textureSampleLevel(cloud, cloudS, q.zyx * vec3f(0.08, 0.03, 0.09), 0.0).x - 0.5); }
  return max(0.12, thick);
}`);

/** Where turbulence pushes a flake from its straight fall. Along z, whole waves per WRAP. */
export const swirl = shader<'vec3'>(`
fn swirl(p: vec3f, t: f32) -> vec3f {
  let a = p.z * ${wave(38)}; let b = p.z * ${wave(101)}; let c = p.z * ${wave(233)};
  var o = vec3f(
    0.75 * sin(a + p.y * 0.31 + t * 0.62) + 0.26 * sin(b - p.y * 0.8 + p.x * 0.5 + t * 1.45) + 0.07 * sin(c + p.y * 2.1 - t * 2.9),
    0.24 * sin(p.x * 0.52 - a + t * 0.8) + 0.13 * sin(p.x * 1.2 + b + t * 1.7) + 0.05 * sin(p.x * 2.3 - c + t * 3.1),
    0.7 * cos(p.x * 0.33 + p.y * 0.27 + t * 0.55) + 0.24 * sin(p.x * 1.05 + p.y * 0.9 - t * 1.6) + 0.07 * sin(p.x * 2.4 - p.y * 1.7 + t * 2.7));
  // The wind lifts over each railing and sinks again behind it.
  let y = p.y - deckH(p.z); let s = abs(p.x) - ${(HALF_WIDTH + 0.15).toFixed(2)};
  o.y += 0.38 * exp(-s * s * 1.1) * smoothstep(-0.4, 0.7, y) * exp(-max(0.0, y - ${RAIL_TOP.toFixed(2)}) * 0.9);
  return o;
}`, [deckH]);
