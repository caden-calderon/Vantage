import { ExternalTexture, LinearFilter, LinearMipmapLinearFilter, RepeatWrapping } from 'three/webgpu';

/** Texels along each side of a tile of detail, and how many tiles fit in a metre, close and coarse: about 0.6 and 1.5 mm a texel, and whole over WRAP. */
export const TEXELS = 512, CLOSE = 3.25, COARSE = 1.3;
const N = TEXELS;

// Detail finer than any light texture: a tile of stone and one of snow, laid on whichever way a surface mostly faces.
// Solid blocks would have no seams, but reading them took 1.7 ms of a frame. Heights in millimetres, on a lattice that repeats every N texels.
const SHAPE = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> tall: array<f32>;
override SNOW: bool;
fn hash(c: vec3i, k: i32, salt: u32) -> vec4f {
  let w = vec3u(((c % k) + k) % k);
  var h = w.x * 374761393u + w.y * 668265263u + w.z * 2147483647u + salt * 1013904223u;
  h = (h ^ (h >> 13u)) * 1274126177u; h = (h ^ (h >> 16u)) * 2246822519u; h ^= h >> 13u;
  return vec4f(vec4u(h, h >> 8u, h >> 16u, h >> 24u) & vec4u(255u)) / 255.0;
}
/** Smooth bumps, about -1 to 1, k of them along a side. */
fn bumps(u: vec3f, k: i32, salt: u32) -> f32 {
  let p = u * f32(k); let i = vec3i(floor(p)); let f = fract(p); let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var s = 0.0;
  for (var c = 0; c < 8; c++) {
    let o = vec3i(c & 1, (c >> 1) & 1, (c >> 2) & 1); let q = mix(1.0 - w, w, vec3f(o));
    s += dot(hash(i + o, k, salt).xyz * 2.0 - 1.0, f - vec3f(o)) * q.x * q.y * q.z;
  }
  return s * 1.6;
}
/** Balls strewn about, k cells along a side, each there with a chance of share: how deep inside one the point is, against the largest there can be. */
fn balls(u: vec3f, k: i32, share: f32, salt: u32) -> f32 {
  let p = u * f32(k); let i = vec3i(floor(p)); let f = fract(p);
  var most = 0.0;
  for (var c = 0; c < 27; c++) {
    let o = vec3i(c % 3, (c / 3) % 3, c / 9) - 1; let h = hash(i + o, k, salt);
    if (h.w > share) { continue; }
    let r = 0.18 + 0.47 * pow(h.w / share, 2.0); let d = vec3f(o) + 0.2 + 0.6 * h.xyz - f;
    most = max(most, sqrt(max(0.0, r * r - dot(d, d))));
  }
  return most / 0.65;
}
@compute @workgroup_size(8, 8) fn shape(@builtin(global_invocation_id) id: vec3u) {
  let u = vec3f((vec2f(id.xy) + 0.5) / ${N}.0, 0.0);
  var h: f32;
  if (SNOW) {
    // Grains clotted together, and crumbs lying among them.
    h = 0.55 * bumps(u, 188, 1u) + 0.6 * bumps(u, 100, 2u) + 0.5 * bumps(u, 44, 3u) + 0.5 * bumps(u, 20, 4u) + 1.5 * balls(u, 44, 0.35, 5u) + 1.2 * balls(u, 116, 0.5, 6u);
  } else {
    // Crystals, a face gone uneven, and pores where softer grains have weathered out, in patches.
    let sore = smoothstep(-0.25, 0.45, bumps(u, 12, 7u));
    h = 0.25 * bumps(u, 188, 1u) + 0.30 * bumps(u, 92, 2u) + 0.35 * bumps(u, 36, 3u) + 0.4 * bumps(u, 16, 4u) - 1.6 * sore * balls(u, 52, 0.35, 5u) - 0.9 * balls(u, 124, 0.08 + 0.25 * sore, 6u);
  }
  tall[id.y * ${N}u + id.x] = h;
}`;

// Red and green: slope along the tile, 0.5 is level and 1 is 45 degrees. Blue: height, 0.5 in the middle.
const SLOPE = /* wgsl */ `
@group(0) @binding(0) var<storage, read> tall: array<f32>;
@group(0) @binding(1) var out: texture_storage_2d<rgba8unorm, write>;
fn at(p: vec2i) -> f32 { let q = vec2u(p + ${N}) % ${N}u; return tall[q.y * ${N}u + q.x]; }
@compute @workgroup_size(8, 8) fn slope(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy); let x = vec2i(1, 0);
  let g = vec2f(at(p + x) - at(p - x), at(p + x.yx) - at(p - x.yx)) * ${(0.5 / (1000 / CLOSE / N)).toFixed(5)};
  textureStore(out, id.xy, vec4f(g * 0.5 + 0.5, at(p) / 8.0 + 0.5, 1.0));
}`;

const HALVE = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var out: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(8, 8) fn halve(@builtin(global_invocation_id) id: vec3u) {
  var sum = vec4f(0.0);
  for (var i = 0u; i < 4u; i++) { sum += textureLoad(source, id.xy * 2u + vec2u(i & 1u, i >> 1u), 0); }
  textureStore(out, id.xy, sum / 4.0);
}`;

export interface Grit { stone: ExternalTexture; snow: ExternalTexture }

/** Made on the GPU as the page loads, in a few milliseconds. */
export function makeGrit(device: GPUDevice): Grit {
  const pipeline = (code: string, entryPoint: string, constants?: Record<string, number>) =>
    device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint, constants } });
  const slope = pipeline(SLOPE, 'slope'), halve = pipeline(HALVE, 'halve'), levels = Math.log2(N) + 1;
  const e = device.createCommandEncoder({ label: 'grit' }), tall = device.createBuffer({ size: N ** 2 * 4, usage: GPUBufferUsage.STORAGE });
  const make = (snow: boolean) => {
    const made = device.createTexture({ label: snow ? 'powder' : 'grit', size: [N, N], mipLevelCount: levels, format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
    const views = Array.from({ length: levels }, (_, i) => made.createView({ baseMipLevel: i, mipLevelCount: 1 }));
    const pass = e.beginComputePass({ label: 'grit' });
    const run = (p: GPUComputePipeline, bound: GPUBindingResource[], n: number) => {
      pass.setPipeline(p);
      pass.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bound.map((resource, binding) => ({ binding, resource })) }));
      pass.dispatchWorkgroups(n, n);
    };
    run(pipeline(SHAPE, 'shape', { SNOW: snow ? 1 : 0 }), [{ buffer: tall }], N / 8);
    run(slope, [{ buffer: tall }, views[0]], N / 8);
    for (let i = 1; i < levels; i++) run(halve, [views[i - 1], views[i]], Math.ceil((N >> i) / 8));
    pass.end();
    const t = new ExternalTexture(made);
    t.wrapS = t.wrapT = RepeatWrapping;
    t.magFilter = LinearFilter; t.minFilter = LinearMipmapLinearFilter;
    t.addEventListener('dispose', () => made.destroy());
    return t;
  };
  const both = { stone: make(false), snow: make(true) };
  device.queue.submit([e.finish()]);
  tall.destroy();
  return both;
}
