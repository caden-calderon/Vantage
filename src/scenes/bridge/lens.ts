import { shader } from '../../core/shader';

/** The camera's part: glow round the lamps, exposure, film curve, colour, grain. */
export const develop = shader(`
fn develop(uv: vec2f, pixel: vec2f, hdr: vec4f, halo: vec4f, exposure: f32, frame: f32) -> vec4f {
  let c = uv - 0.5;
  var x = mix(hdr.rgb, halo.rgb * 0.3, 0.13) * exposure * (1.0 - 0.4 * dot(c, c));
  // One curve for the strongest channel, so amber stays amber through the haze; only the lamps burn out to cream.
  let m = max(max(x.r, x.g), max(x.b, 1e-5));
  let e = pow(m, 1.42);
  let y = e / (e + 0.4);
  x = mix(x / m * y, vec3f(1.0, 0.91, 0.62) * y, 0.95 * y * y * y * y);
  let l = dot(x, vec3f(0.2126, 0.7152, 0.0722));
  x = pow(clamp(x, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
  let s = fract(sin(dot(pixel + fract(frame * 0.61803) * 311.0, vec2f(12.9898, 78.233))) * 43758.5453) + fract(sin(dot(pixel + fract(frame * 0.7548) * 173.0, vec2f(39.346, 11.135))) * 24634.6345) - 1.0;
  return vec4f(x + s * 0.02 * (1.0 - 0.6 * l), 1.0);
}`);
