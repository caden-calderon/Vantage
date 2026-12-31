import { Color, DepthTexture, ExternalTexture, HalfFloatType, LinearMipmapLinearFilter, Matrix4, PerspectiveCamera, RenderTarget, RendererUtils, type Scene, Vector3, type WebGPURenderer } from 'three/webgpu';
import { sampler, texture, uniform } from 'three/tsl';
import { shader } from '../core/shader';
import type { World } from './data';

/**
 * What a place looks like from its middle, in every direction: taken once with the page's own light, then kept in as many degrees of blur as things are rough. What is smooth finds in it the lamp it stands under,
 * the window behind it, the lights of the tree. Box: the walls (metres, in the lot's own axes, y up), so that a lamp is mirrored where it hangs and not as if it were miles off.
 */
export interface Mirror { lot: number; lo: [number, number, number]; hi: [number, number, number]; at: [number, number, number] }
/** The same with the axes it is given in, and whose it is: `in3`, the rooms of lot 3, or `yard3`, what stands about it. */
export interface Place extends Omit<Mirror, 'lot'> { own: string; x: number; y: number; z: number; yaw: number }

/** What is polished enough to be worth it out of doors, and how high above the ground one stands to look round from there: over its own roof. */
const POLISHED: Record<string, number> = { wagon: 1.95, van: 2.15, pickup: 2.1, sedan_old: 1.85, sedan_new: 1.8, sedan_buried: 1.9, payphone: 1.6 };

/** Every room there is to walk into, and every car. */
export function placesOf(world: World): Place[] {
  const { lots, things, mirrors = [] } = world.head;
  return [...mirrors.map(({ lot, ...m }) => { const l = lots[lot]; return { ...m, own: `in${lot}`, x: l.x, y: l.y, z: l.z, yaw: l.yaw }; }), ...things.flatMap((t) => {
    const up = POLISHED[t.asset], lot = t.lot ? lots.findIndex((l) => l.name === t.lot) : lots.length;
    if (!up) return [];
    const [x, z] = lot < lots.length ? [lots[lot].x, lots[lot].z] : [0, 0], at: [number, number, number] = [t.x - x, t.y + up, t.z - z];
    return [{ own: `yard${lot}`, x, y: 0, z, yaw: 0, at, lo: [at[0] - 13, t.y - 0.05, at[2] - 13] as [number, number, number], hi: [at[0] + 13, t.y + 8, at[2] + 13] as [number, number, number] }];
  })];
}

/** Texels along a side of the sharpest, and how many sizes there are, each rougher: 256 down to 8. */
const SIDE = 256;
export const LEVELS = 6;
/** All directions are folded into a square; it runs on a little past its edge, or the coarsest size would show a seam. */
const FOLD = 4 / 3;
const f = (n: number) => n.toFixed(5);

const FILTER = /* wgsl */ `
@group(0) @binding(0) var faces: texture_2d_array<f32>;
@group(0) @binding(1) var soft: sampler;
@group(0) @binding(2) var out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var<uniform> lay: vec4f; // which place, texels along a side, roughness, unused
fn seen(d: vec3f) -> vec3f {
  let a = abs(d); var i = 0; var u: f32; var v: f32; var w: f32;
  // As the cameras below stand: ahead, right, up.
  if (a.x >= a.y && a.x >= a.z) { w = a.x; if (d.x > 0.0) { i = 0; u = d.z; } else { i = 1; u = -d.z; } v = d.y; }
  else if (a.y >= a.z) { w = a.y; u = d.x; if (d.y > 0.0) { i = 2; v = d.z; } else { i = 3; v = -d.z; } }
  else { w = a.z; v = d.y; if (d.z > 0.0) { i = 4; u = -d.x; } else { i = 5; u = d.x; } }
  let c = textureSampleLevel(faces, soft, vec2f(0.5 + 0.5 * u / w, 0.5 - 0.5 * v / w), i, 0.0);
  return min(c.rgb, vec3f(40.0));
}
fn unfold(p: vec2f) -> vec3f {
  var q = p;
  if (abs(q.x) > 1.0) { q = vec2f(sign(q.x) * (2.0 - abs(q.x)), -q.y); }
  if (abs(q.y) > 1.0) { q = vec2f(-q.x, sign(q.y) * (2.0 - abs(q.y))); }
  var d = vec3f(q.x, 1.0 - abs(q.x) - abs(q.y), q.y);
  if (d.y < 0.0) { d = vec3f((1.0 - abs(d.z)) * select(-1.0, 1.0, d.x >= 0.0), d.y, (1.0 - abs(d.x)) * select(-1.0, 1.0, d.z >= 0.0)); }
  return normalize(d);
}
@compute @workgroup_size(8, 8) fn blur(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec2f(id.xy) >= lay.yy)) { return; }
  let n = unfold(((vec2f(id.xy) + 0.5) / lay.y * 2.0 - 1.0) * ${FOLD});
  var sum = vec3f(0.0); var total = 0.0;
  if (lay.z < 0.03) { sum = seen(n); total = 1.0; }
  else {
    let a = lay.z * lay.z; let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9); let x = normalize(cross(up, n)); let y = cross(n, x);
    const N = 1024u;
    for (var i = 0u; i < N; i++) {
      let u = (f32(i) + 0.5) / f32(N); let t = f32(reverseBits(i)) * 2.3283064365386963e-10 * 6.2831853;
      let c = sqrt((1.0 - u) / (1.0 + (a * a - 1.0) * u)); let s = sqrt(max(0.0, 1.0 - c * c));
      let h = x * (s * cos(t)) + y * (s * sin(t)) + n * c; let l = 2.0 * dot(n, h) * h - n; let w = dot(n, l);
      if (w > 0.0) { sum += seen(l) * w; total += w; }
    }
  }
  textureStore(out, id.xy, i32(lay.x), vec4f(sum / max(total, 1e-6), 1.0));
}`;

/** Ahead and up of the six cameras, in the place's own axes; right is their cross product. */
const WAYS: [Vector3, Vector3][] = ([[1, 0, 0, 0, 1, 0], [-1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 1], [0, -1, 0, 0, 0, -1], [0, 0, 1, 0, 1, 0], [0, 0, -1, 0, 1, 0]]).map((v) => [new Vector3(v[0], v[1], v[2]), new Vector3(v[3], v[4], v[5])]);

export class Mirrors {
  private kept: GPUTexture;
  readonly all;
  private picture: ExternalTexture;
  /** By owner: 0 until all of its own are taken; until then nothing may look into one that is still black. */
  private ready = new Map<string, { value: number }>();
  private taken = new Set<number>();
  private pipeline: GPUComputePipeline | undefined;

  constructor(private device: GPUDevice, readonly places: Place[]) {
    this.kept = device.createTexture({ label: 'mirrors', size: [SIDE, SIDE, Math.max(2, places.length)], mipLevelCount: LEVELS, format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
    this.picture = new ExternalTexture(this.kept);
    this.picture.minFilter = LinearMipmapLinearFilter;
    (this.picture as { isArrayTexture: boolean }).isArrayTexture = true;
    this.all = texture(this.picture);
  }

  /** Inputs of what `code` gives. */
  inputs(own: string): Record<string, unknown> {
    if (!this.ready.has(own)) this.ready.set(own, uniform(0));
    return { mirrors: this.all, mirrorS: sampler(this.all), mirrorsUp: this.ready.get(own) };
  }

  /** Which are still to be taken, of owners that are there. */
  left(there: (own: string) => boolean): number[] { return this.places.flatMap((p, i) => (!this.taken.has(i) && there(p.own) ? [i] : [])); }

  has(own: string): boolean { return this.places.some((p) => p.own === own); }

  /** The nearest place's picture, for whatever belongs to one owner: `mirrored(q, d, lod)`, q and d in the place's own axes, light coming along d from what stands there. Alpha 0 where there is none. */
  code(own: string): ReturnType<typeof shader> {
    const mine = this.places.flatMap((m, i) => (m.own === own ? [{ ...m, i }] : [])), v = (x: number[]) => `vec3f(${x.map(f).join(', ')})`;
    return shader(`
fn mirrored(q: vec3f, d: vec3f, lod: f32, mirrors: texture_2d_array<f32>, mirrorS: sampler, up: f32) -> vec4f {
  if (up < 0.5) { return vec4f(0.0); }
  var lo = array<vec3f, ${mine.length}>(${mine.map((m) => v(m.lo)).join(', ')}); var hi = array<vec3f, ${mine.length}>(${mine.map((m) => v(m.hi)).join(', ')}); var at = array<vec3f, ${mine.length}>(${mine.map((m) => v(m.at)).join(', ')});
  var which = array<i32, ${mine.length}>(${mine.map((m) => m.i).join(', ')});
  var best = 0; var least = 1e9; var close = 1e9;
  // The one it stands in, or the one it is least far out of; of several, as with two cars side by side, the one whose middle is nearest.
  for (var i = 0; i < ${mine.length}; i++) { let o = max(lo[i] - q, q - hi[i]); let off = max(0.0, max(o.x, max(o.y, o.z))); let far = distance(q, at[i]); if (off < least - 1e-3 || (off < least + 1e-3 && far < close)) { least = min(least, off); best = i; close = far; } }
  if (least > 1.2) { return vec4f(0.0); }
  let p = clamp(q, lo[best] + 0.01, hi[best] - 0.01);
  let s = select(vec3f(-1.0), vec3f(1.0), d >= vec3f(0.0)) * max(abs(d), vec3f(1e-4)); let far = select(lo[best], hi[best], d >= vec3f(0.0)) - p; let t = far / s;
  let w = p + d * min(t.x, min(t.y, t.z)) - at[best];
  let a = w / (abs(w.x) + abs(w.y) + abs(w.z)); var e = a.xz;
  if (a.y < 0.0) { e = (1.0 - abs(a.zx)) * select(vec2f(-1.0), vec2f(1.0), a.xz >= vec2f(0.0)); }
  return vec4f(textureSampleLevel(mirrors, mirrorS, e * ${f(0.5 / FOLD)} + 0.5, which[best], lod).rgb, 1.0);
}`);
  }

  /** Takes some of them. `before` gets everything ready for being seen from a camera. */
  take(renderer: WebGPURenderer, scene: Scene, samples: number, night: Vector3, before: (camera: PerspectiveCamera) => void, which: number[]): void {
    const { device, places, kept } = this;
    if (!which.length) return;
    const depth = new DepthTexture(SIDE, SIDE), target = new RenderTarget(SIDE, SIDE, { type: HalfFloatType, samples, depthTexture: depth }), camera = new PerspectiveCamera(90, 1, 0.05, 260);
    const faces = device.createTexture({ label: 'mirror faces', size: [SIDE, SIDE, 6], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const pipeline = this.pipeline ??= device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: FILTER }) } }), soft = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
    const number = (x: number[]) => { const b = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, new Float32Array(x)); return b; };
    const spent: GPUBuffer[] = [], turn = new Matrix4(), right = new Vector3(), ahead = new Vector3(), up = new Vector3(), y = new Vector3(0, 1, 0);
    const state = RendererUtils.resetRendererState(renderer, {} as never);
    // Behind everything the sky, as an even glow.
    renderer.setClearColor(new Color(night.x, night.y, night.z).multiplyScalar(0.3183 * 0.7), 1);
    which.forEach((i) => {
      const m = places[i];
      const c = Math.cos(m.yaw), s = Math.sin(m.yaw);
      WAYS.forEach(([a, u], face) => {
        ahead.copy(a).applyAxisAngle(y, m.yaw); up.copy(u).applyAxisAngle(y, m.yaw); right.crossVectors(ahead, up);
        camera.position.set(m.x + m.at[0] * c + m.at[2] * s, m.y + m.at[1], m.z - m.at[0] * s + m.at[2] * c);
        camera.quaternion.setFromRotationMatrix(turn.makeBasis(right, up, ahead.negate()));
        camera.updateMatrixWorld();
        before(camera);
        renderer.setRenderTarget(target);
        renderer.render(scene, camera);
        const from = (renderer.backend as unknown as { get(t: unknown): { texture: GPUTexture } }).get(target.texture).texture, e = device.createCommandEncoder();
        e.copyTextureToTexture({ texture: from }, { texture: faces, origin: [0, 0, face] }, [SIDE, SIDE]);
        device.queue.submit([e.finish()]);
      });
      const e = device.createCommandEncoder({ label: 'mirror' }), pass = e.beginComputePass();
      pass.setPipeline(pipeline);
      for (let level = 0; level < LEVELS; level++) {
        const side = SIDE >> level, lay = number([i, side, level / (LEVELS - 1), 0]);
        spent.push(lay);
        pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
          { binding: 0, resource: faces.createView({ dimension: '2d-array' }) }, { binding: 1, resource: soft }, { binding: 2, resource: kept.createView({ dimension: '2d-array', baseMipLevel: level, mipLevelCount: 1 }) },
          { binding: 3, resource: { buffer: lay } }] }));
        pass.dispatchWorkgroups(Math.ceil(side / 8), Math.ceil(side / 8));
      }
      pass.end();
      device.queue.submit([e.finish()]);
    });
    RendererUtils.restoreRendererState(renderer, state);
    target.dispose(); depth.dispose(); faces.destroy();
    for (const b of spent) b.destroy();
    for (const i of which) this.taken.add(i);
    for (const [own, up] of this.ready) if (places.every((p, i) => p.own !== own || this.taken.has(i))) up.value = 1;
  }

  dispose(): void { this.picture.dispose(); this.kept.destroy(); }
}

/** Fields of light the page's solids need besides: how much a smooth thing throws back straight on and at a slant, and of what colour. Karis' fit for small screens. */
export const polish = shader<'vec3'>(`
fn polish(f0: vec3f, rough: f32, facing: f32) -> vec3f {
  let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
  let a = min(r.x * r.x, exp2(-9.28 * facing)) * r.x + r.y; let ab = vec2f(-1.04, 1.04) * a + r.zw;
  return f0 * ab.x + ab.y;
}`);
