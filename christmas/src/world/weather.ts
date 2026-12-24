import { shader } from '../core/shader';
import { D, W } from './layout';

/** Whole waves over the tile, along x and along z. */
const kx = (n: number) => ((2 * Math.PI * n) / W).toFixed(6), kz = (n: number) => ((2 * Math.PI * n) / D).toFixed(6);

/** How thick the snow is here, 1 on average: slow curtains, slanted the way it falls and carried by the wind. Shared by haze and flakes. The noise is laid on in whole turns over the tile. */
export const curtains = shader<'float'>(`
fn curtains(p: vec3f, drift: vec3f, d: f32, cloud: texture_3d<f32>, cloudS: sampler) -> f32 {
  var q = p - drift * 0.9;
  q.x += q.y * 0.4; q.z -= q.y * 0.3;
  let wide = textureSampleLevel(cloud, cloudS, q * vec3f(${(5 / W).toFixed(8)}, 0.011, ${(4 / D).toFixed(8)}), 0.0).x;
  var thick = 1.0 + 1.3 * (wide - 0.5);
  if (d < 50.0) { thick += 0.9 * (1.0 - d * 0.02) * (textureSampleLevel(cloud, cloudS, q * vec3f(${(20 / W).toFixed(8)}, 0.03, ${(20 / D).toFixed(8)}), 0.0).x - 0.5); }
  return max(0.15, thick);
}`);

/** Where turbulence pushes a flake from its straight fall. A still night: it wanders more than it is driven. */
export const swirl = shader<'vec3'>(`
fn swirl(p: vec3f, t: f32) -> vec3f {
  let a = p.z * ${kz(14)}; let b = p.z * ${kz(37)}; let c = p.z * ${kz(86)};
  let e = p.x * ${kx(21)}; let f = p.x * ${kx(49)}; let g = p.x * ${kx(94)};
  return vec3f(
    0.55 * sin(a + p.y * 0.31 + t * 0.42) + 0.2 * sin(b - p.y * 0.8 + e + t * 0.95) + 0.06 * sin(c + p.y * 2.1 - t * 1.9),
    0.17 * sin(e - a + t * 0.6) + 0.1 * sin(f + b + t * 1.2) + 0.04 * sin(g - c + t * 2.1),
    0.5 * cos(e + p.y * 0.27 + t * 0.4) + 0.18 * sin(f + p.y * 0.9 - t * 1.1) + 0.06 * sin(g - p.y * 1.7 + t * 1.8));
}`);
