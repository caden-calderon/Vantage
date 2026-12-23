import { ExternalTexture, LinearFilter, Node, type NodeFrame, NodeUpdateType, type PassNode, type Texture, type TextureNode, type WebGPURenderer } from 'three/webgpu';
import { passTexture } from 'three/tsl';

/** The GPU itself, for what three has no quick way to do. The renderer must be ready. */
export const deviceOf = (r: WebGPURenderer): GPUDevice => (r.backend as unknown as { device: GPUDevice }).device;

/** Reach of the blur at each size, in texels, and how much each adds: three's bloom at strength 1, radius 0.75, threshold 0. */
const REACH = [6, 10, 14, 18, 22], SHARE = [0.4, 0.5, 0.6, 0.7, 0.8];

/** The 11-bit kind is half the size, but rounds down at every pass, and the exposure is metered from the end of twelve. */
const FORMAT = 'rgba16float';

const COVER = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var soft: sampler;
struct Corner { @builtin(position) at: vec4f, @location(0) uv: vec2f }
@vertex fn corner(@builtin(vertex_index) i: u32) -> Corner {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Corner(vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), p);
}`;

// Black stays black, and a value gone wild does not spread.
const BRIGHT = `${COVER}
@fragment fn draw(c: Corner) -> @location(0) vec4f {
  let x = clamp(textureSampleLevel(source, soft, c.uv, 0.0).rgb, vec3f(0.0), vec3f(65000.0));
  return vec4f(x * smoothstep(0.0, 0.01, dot(x, vec3f(0.2126, 0.7152, 0.0722))), 1.0);
}`;

/** A Gaussian one way, neighbouring texels read in pairs. */
const blur = (reach: number, across: boolean) => {
  const sigma = reach / 3, w = Array.from({ length: reach + 1 }, (_, i) => (i < reach ? (0.39894 * Math.exp((-0.5 * i * i) / (sigma * sigma))) / sigma : 0));
  let sum = `textureSampleLevel(source, soft, c.uv, 0.0).rgb * ${w[0].toFixed(6)}`;
  for (let i = 1; i < reach; i += 2) {
    const both = w[i] + w[i + 1], at = `texel * ${((i * w[i] + (i + 1) * w[i + 1]) / both).toFixed(6)}`;
    sum += `\n    + (textureSampleLevel(source, soft, c.uv + ${at}, 0.0).rgb + textureSampleLevel(source, soft, c.uv - ${at}, 0.0).rgb) * ${both.toFixed(6)}`;
  }
  // Across, the source is the size above: its texels are half as wide as the ones being drawn.
  return `${COVER}
@group(0) @binding(2) var<uniform> size: vec4f;
@fragment fn draw(c: Corner) -> @location(0) vec4f {
  let texel = vec2f(${across ? 'size.x, 0.0' : '0.0, size.y'});
  return vec4f(${sum}, 1.0);
}`;
};

const GATHER = `${COVER}
${[1, 2, 3, 4].map((i) => `@group(0) @binding(${i + 1}) var size${i}: texture_2d<f32>;`).join('\n')}
@fragment fn draw(c: Corner) -> @location(0) vec4f {
  return vec4f(textureSampleLevel(source, soft, c.uv, 0.0).rgb * ${SHARE[0]}${[1, 2, 3, 4].map((i) => ` + textureSampleLevel(size${i}, soft, c.uv, 0.0).rgb * ${SHARE[i]}`).join('')}, 1.0);
}`;

/**
 * The glow round bright things: the picture blurred at five sizes and added up. The same as three's BloomNode, but its twelve
 * passes go to the GPU in one piece rather than twelve.
 */
export class Glow extends Node {
  static get type(): string { return 'Glow'; }
  readonly texture = new ExternalTexture();
  /** What shaders read. Asking for it draws it first. */
  readonly out: TextureNode;
  private pipelines: GPURenderPipeline[];
  private soft: GPUSampler;
  private from: GPUTexture | null = null;
  private made: { destroy(): void }[] = [];
  private passes: { pipeline: GPURenderPipeline; group: GPUBindGroup; into: GPUTextureView }[] = [];

  constructor(private picture: PassNode, private device: GPUDevice) {
    super('vec4');
    this.updateBeforeType = NodeUpdateType.FRAME;
    this.texture.minFilter = this.texture.magFilter = LinearFilter;
    this.texture.generateMipmaps = false;
    this.out = passTexture(this as unknown as PassNode, this.texture as Texture) as unknown as TextureNode;
    this.soft = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
    const make = (code: string) => {
      const module = device.createShaderModule({ code });
      return device.createRenderPipeline({ layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: FORMAT }] } });
    };
    this.pipelines = [make(BRIGHT), ...REACH.flatMap((r) => [make(blur(r, true)), make(blur(r, false))]), make(GATHER)];
    this.resize(null, 8, 8);
  }

  override setup(): Node { return this.out as unknown as Node; }

  private resize(from: GPUTexture | null, width: number, height: number): void {
    const { device, soft } = this;
    for (const m of this.made) m.destroy();
    this.made = []; this.passes = []; this.from = from;
    const target = (w: number, h: number, name: string) => {
      const t = device.createTexture({ label: `glow ${name}`, size: [w, h], format: FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      this.made.push(t);
      return t.createView();
    };
    const add = (n: number, source: GPUTextureView, into: GPUTextureView, more: GPUBindingResource[] = []) => {
      const pipeline = this.pipelines[n];
      this.passes.push({ pipeline, into, group: device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [source, soft, ...more].map((resource, binding) => ({ binding, resource })) }) });
    };
    let w = Math.max(1, width >> 1), h = Math.max(1, height >> 1);
    const result = device.createTexture({ label: 'glow', size: [w, h], format: FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.made.push(result);
    if (from) {
      const bright = target(w, h, 'bright'), blurred: GPUTextureView[] = [];
      add(0, from.createView(), bright);
      let source = bright;
      REACH.forEach((_, i) => {
        const size = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(size, 0, new Float32Array([1 / w, 1 / h, 0, 0]));
        this.made.push(size);
        const half = target(w, h, `across ${i}`), both = target(w, h, `down ${i}`);
        add(1 + i * 2, source, half, [{ buffer: size }]);
        add(2 + i * 2, half, both, [{ buffer: size }]);
        blurred.push(source = both);
        w = Math.max(1, w >> 1); h = Math.max(1, h >> 1);
      });
      add(this.pipelines.length - 1, blurred[0], result.createView(), blurred.slice(1));
    }
    this.texture.dispose();
    this.texture.sourceTexture = result;
    this.texture.needsUpdate = true;
  }

  override updateBefore(frame: NodeFrame): undefined {
    frame.updateBeforeNode(this.picture);
    const { device } = this, from = (frame.renderer!.backend as unknown as { get(t: Texture): { texture: GPUTexture } }).get(this.picture.renderTarget.texture).texture;
    if (from !== this.from) this.resize(from, from.width, from.height);
    const e = device.createCommandEncoder({ label: 'glow' });
    for (const { pipeline, group, into } of this.passes) {
      const p = e.beginRenderPass({ colorAttachments: [{ view: into, loadOp: 'clear', storeOp: 'store' }] });
      p.setPipeline(pipeline); p.setBindGroup(0, group); p.draw(3); p.end();
    }
    device.queue.submit([e.finish()]);
  }

  override dispose(): void { super.dispose(); for (const m of this.made) m.destroy(); this.texture.dispose(); }
}
