import { ExternalTexture, LinearFilter, LinearMipmapLinearFilter, RepeatWrapping } from 'three/webgpu';

/** Texels along each side of a block of detail, and how many blocks fit in a metre, close and coarse: about 0.6 mm a texel, and whole over WRAP. */
const N = 128;
export const BLOCKS = 13, COARSE = 5.2;

// Detail finer than any light texture, as solid blocks of stone and of snow that the carving is cut from: no seams, no stretching.
// Heights in millimetres, on a lattice that repeats every N texels.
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
@compute @workgroup_size(8, 8, 4) fn shape(@builtin(global_invocation_id) id: vec3u) {
  let u = (vec3f(id) + 0.5) / ${N}.0;
  var h: f32;
  if (SNOW) {
    // Grains clotted together, and crumbs lying among them.
    h = 0.55 * bumps(u, 47, 1u) + 0.6 * bumps(u, 25, 2u) + 0.5 * bumps(u, 11, 3u) + 0.5 * bumps(u, 5, 4u) + 1.5 * balls(u, 11, 0.35, 5u) + 1.2 * balls(u, 29, 0.5, 6u);
  } else {
    // Crystals, a face gone uneven, and pores where softer grains have weathered out, in patches.
    let sore = smoothstep(-0.25, 0.45, bumps(u, 3, 7u));
    h = 0.25 * bumps(u, 47, 1u) + 0.30 * bumps(u, 23, 2u) + 0.35 * bumps(u, 9, 3u) + 0.4 * bumps(u, 4, 4u) - 1.6 * sore * balls(u, 13, 0.35, 5u) - 0.9 * balls(u, 31, 0.08 + 0.25 * sore, 6u);
  }
  tall[(id.z * ${N}u + id.y) * ${N}u + id.x] = h;
}`;

// Red, green, blue: slope along x, y and z, 0.5 is level and 1 is 45 degrees. Alpha: height, 0.5 in the middle.
const SLOPE = /* wgsl */ `
@group(0) @binding(0) var<storage, read> tall: array<f32>;
@group(0) @binding(1) var out: texture_storage_3d<rgba8unorm, write>;
fn at(p: vec3i) -> f32 { let q = vec3u(p + ${N}) % ${N}u; return tall[(q.z * ${N}u + q.y) * ${N}u + q.x]; }
@compute @workgroup_size(8, 8, 4) fn slope(@builtin(global_invocation_id) id: vec3u) {
  let p = vec3i(id); let x = vec3i(1, 0, 0);
  let g = vec3f(at(p + x) - at(p - x), at(p + x.yxz) - at(p - x.yxz), at(p + x.yzx) - at(p - x.yzx)) * ${(0.5 / (1000 / BLOCKS / N)).toFixed(5)};
  textureStore(out, id, vec4f(g * 0.5 + 0.5, at(p) / 8.0 + 0.5));
}`;

const HALVE = /* wgsl */ `
@group(0) @binding(0) var source: texture_3d<f32>;
@group(0) @binding(1) var out: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(4, 4, 4) fn halve(@builtin(global_invocation_id) id: vec3u) {
  var sum = vec4f(0.0);
  for (var i = 0u; i < 8u; i++) { sum += textureLoad(source, id * 2u + vec3u(i & 1u, (i >> 1u) & 1u, i >> 2u), 0); }
  textureStore(out, id, sum / 8.0);
}`;

export interface Grit { stone: ExternalTexture; snow: ExternalTexture }

/** Made on the GPU as the page loads, in a few milliseconds. */
export function makeGrit(device: GPUDevice): Grit {
  const pipeline = (code: string, entryPoint: string, constants?: Record<string, number>) =>
    device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint, constants } });
  const slope = pipeline(SLOPE, 'slope'), halve = pipeline(HALVE, 'halve'), levels = Math.log2(N) + 1;
  const e = device.createCommandEncoder({ label: 'grit' }), tall = device.createBuffer({ size: N ** 3 * 4, usage: GPUBufferUsage.STORAGE });
  const make = (snow: boolean) => {
    const made = device.createTexture({ label: snow ? 'powder' : 'grit', size: [N, N, N], dimension: '3d', mipLevelCount: levels, format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
    const views = Array.from({ length: levels }, (_, i) => made.createView({ baseMipLevel: i, mipLevelCount: 1 }));
    const pass = e.beginComputePass({ label: 'grit' });
    const run = (p: GPUComputePipeline, bound: GPUBindingResource[], n: number, deep: number) => {
      pass.setPipeline(p);
      pass.setBindGroup(0, device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bound.map((resource, binding) => ({ binding, resource })) }));
      pass.dispatchWorkgroups(n, n, deep);
    };
    run(pipeline(SHAPE, 'shape', { SNOW: snow ? 1 : 0 }), [{ buffer: tall }], N / 8, N / 4);
    run(slope, [{ buffer: tall }, views[0]], N / 8, N / 4);
    for (let i = 1; i < levels; i++) { const n = Math.ceil((N >> i) / 4); run(halve, [views[i - 1], views[i]], n, n); }
    pass.end();
    const t = new ExternalTexture(made);
    // three asks this of a texture to know its shape, and has no class for one made elsewhere.
    (t as unknown as { isData3DTexture: boolean }).isData3DTexture = true;
    t.wrapS = t.wrapT = RepeatWrapping;
    (t as unknown as { wrapR: number }).wrapR = RepeatWrapping;
    t.magFilter = LinearFilter; t.minFilter = LinearMipmapLinearFilter;
    t.addEventListener('dispose', () => made.destroy());
    return t;
  };
  const both = { stone: make(false), snow: make(true) };
  device.queue.submit([e.finish()]);
  tall.destroy();
  return both;
}
