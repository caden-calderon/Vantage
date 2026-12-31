/**
 * Pictures packed four times smaller on the GPU as they load (BC7, a byte a texel, with mipmaps). They travel as AVIF,
 * which is smaller still, and the browser unpacks that by itself: no decoder to download.
 */
const MIPS = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var soft: sampler;
struct Corner { @builtin(position) at: vec4f, @location(0) uv: vec2f }
@vertex fn corner(@builtin(vertex_index) i: u32) -> Corner {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Corner(vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), p);
}
@fragment fn halve(c: Corner) -> @location(0) vec4f { return textureSampleLevel(source, soft, c.uv, 0.0); }
// Light is stored as roots: four of them are averaged as the light they stand for, or bright spots would dim with distance.
@fragment fn light(c: Corner) -> @location(0) vec4f {
  let o = 1.0 / vec2f(textureDimensions(source)); var sum = vec4f(0.0);
  for (var i = 0; i < 4; i++) { let x = textureSampleLevel(source, soft, c.uv + o * (vec2f(f32(i & 1), f32(i >> 1)) - 0.5), 0.0); sum += x * x; }
  return sqrt(sum * 0.25);
}`;

/** Which of a block's 16 texels, a bit each, lie on the second of two lines: the 64 ways BC7 knows. */
const SPLITS = [
  0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80, 0xc800, 0xffec, 0xfe80, 0xe800, 0xffe8, 0xff00, 0xfff0, 0xf000,
  0xf710, 0x008e, 0x7100, 0x08ce, 0x008c, 0x7310, 0x3100, 0x8cce, 0x088c, 0x3110, 0x6666, 0x366c, 0x17e8, 0x0ff0, 0x718e, 0x399c,
  0xaaaa, 0xf0f0, 0x5a5a, 0x33cc, 0x3c3c, 0x55aa, 0x9696, 0xa55a, 0x73ce, 0x13c8, 0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660,
  0x0272, 0x04e4, 0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c, 0x9336, 0x9cc6, 0x817e, 0xe718, 0xccf0, 0x0fcc, 0x7744, 0xee22,
];
/** The texel of the second line whose step is stored a bit short. */
const ANCHORS = [
  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
  15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
];

// BC7, two of its modes. Mode 6: all 16 texels lie on one line through colour space, 16 steps along it. Mode 1: the block is
// split between two lines of 8 steps, for where a lit patch of the texture meets a dark one. The closer of the two is kept.
const PACK = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> blocks: array<vec4u>;
@group(0) @binding(2) var<uniform> lays: array<vec4u, 2>; // first block, blocks from row to row, blocks across, blocks down; the row of blocks to begin with
const SPLITS = array<u32, 64>(${SPLITS.map((v) => `${v}u`).join(', ')});
const ANCHORS = array<u32, 64>(${ANCHORS.map((v) => `${v}u`).join(', ')});
var<private> px: array<vec3f, 16>;
var<private> steps: array<u32, 16>;
var<private> out: vec4u;
var<private> bit: u32;

struct Line { mean: vec3f, way: vec3f, off: f32 }
/** The line closest to the chosen texels, and how far off it they lie, squared and summed. */
fn through(chosen: u32) -> Line {
  var mean = vec3f(0.0);
  for (var i = 0u; i < 16u; i++) { if (((chosen >> i) & 1u) == 1u) { mean += px[i]; } }
  mean /= f32(countOneBits(chosen));
  var spread = mat3x3f();
  for (var i = 0u; i < 16u; i++) { if (((chosen >> i) & 1u) == 1u) { let d = px[i] - mean; spread += mat3x3f(d * d.x, d * d.y, d * d.z); } }
  // The direction the colours spread most, starting from whichever channel varies most.
  var way = spread[0];
  if (spread[1].y > spread[0].x) { way = spread[1]; }
  if (spread[2].z > max(spread[0].x, spread[1].y)) { way = spread[2]; }
  for (var i = 0; i < 5; i++) { way = spread * (way / max(length(way), 1e-6)); }
  let most = length(way);
  return Line(mean, way / max(most, 1e-6), max(0.0, spread[0].x + spread[1].y + spread[2].z - most));
}

/** The nearest whole numbers up to top whose lowest bit is low: all three channels share it. */
fn end(e: vec3f, top: f32, low: f32) -> vec3f {
  return clamp(round((clamp(e, vec3f(0.0), vec3f(255.0)) * top / 255.0 - low) * 0.5), vec3f(0.0), vec3f((top - 1.0) * 0.5)) * 2.0 + low;
}
fn miss(e: vec3f, top: f32, low: f32) -> f32 { let d = end(e, top, low) * 255.0 / top - e; return dot(d, d); }

struct Ends { a: vec3f, b: vec3f, off: f32 }
/** Sets the steps of the chosen texels along their line, and says where it ends. The anchor's step comes out in the lower half. */
fn fit(chosen: u32, anchor: u32, line: Line, top: f32, most: f32, paired: bool) -> Ends {
  var low = 0.0; var high = 0.0;
  for (var i = 0u; i < 16u; i++) { if (((chosen >> i) & 1u) == 1u) { let t = dot(px[i] - line.mean, line.way); low = min(low, t); high = max(high, t); } }
  let e = line.mean + line.way * low; let f = line.mean + line.way * high;
  var bits = vec2f(step(miss(e, top, 1.0), miss(e, top, 0.0)), step(miss(f, top, 1.0), miss(f, top, 0.0)));
  if (paired) { bits = vec2f(step(miss(e, top, 1.0) + miss(f, top, 1.0), miss(e, top, 0.0) + miss(f, top, 0.0))); }
  var a = end(e, top, bits.x); var b = end(f, top, bits.y);
  let wide = 255.0 / top;
  if (dot(px[anchor] - a * wide, b - a) > 0.5 * wide * dot(b - a, b - a)) { let was = a; a = b; b = was; }
  let from0 = a * wide; let along = (b - a) * wide; let scale = most / max(dot(along, along), 1e-6);
  var off = 0.0;
  for (var i = 0u; i < 16u; i++) { if (((chosen >> i) & 1u) == 1u) {
    let k = clamp(round(dot(px[i] - from0, along) * scale), 0.0, select(most, (most - 1.0) * 0.5, i == anchor));
    let d = from0 + along * k / most - px[i];
    off += dot(d, d); steps[i] = u32(k);
  } }
  return Ends(a, b, off);
}

fn put(v: u32, n: u32) {
  let word = bit >> 5u; let shift = bit & 31u;
  out[word] |= v << shift;
  if (shift + n > 32u) { out[word + 1u] |= v >> (32u - shift); }
  bit += n;
}

@compute @workgroup_size(8, 8) fn pack(@builtin(global_invocation_id) nth: vec3u) {
  let lay = lays[0]; let id = nth + vec3u(0u, lays[1].x, 0u);
  if (any(id.xy >= lay.zw)) { return; }
  let last = textureDimensions(source) - 1u;
  for (var i = 0u; i < 16u; i++) { px[i] = textureLoad(source, min(id.xy * 4u + vec2u(i & 3u, i >> 2u), last), 0).rgb * 255.0; }

  let one = fit(0xffffu, 0u, through(0xffffu), 255.0, 15.0, false);
  let whole = steps;
  var best = 0u; var least = 1e30;
  if (one.off > 48.0) {
    for (var s = 0u; s < 64u; s++) {
      let off = through(SPLITS[s]).off + through(0xffffu ^ SPLITS[s]).off;
      if (off < least) { least = off; best = s; }
    }
  }
  if (least < one.off) {
    let second = SPLITS[best]; let anchor = ANCHORS[best];
    let p = fit(0xffffu ^ second, 0u, through(0xffffu ^ second), 127.0, 7.0, true);
    let q = fit(second, anchor, through(second), 127.0, 7.0, true);
    if (p.off + q.off < one.off) {
      put(2u, 2u); put(best, 6u);
      let ends = array<vec3u, 4>(vec3u(p.a), vec3u(p.b), vec3u(q.a), vec3u(q.b));
      for (var c = 0u; c < 3u; c++) { for (var e = 0u; e < 4u; e++) { put(ends[e][c] >> 1u, 6u); } }
      // Both ends of a line share one low bit.
      put(ends[0].x & 1u, 1u); put(ends[2].x & 1u, 1u);
      for (var i = 0u; i < 16u; i++) { put(steps[i], select(3u, 2u, i == 0u || i == anchor)); }
      blocks[lay.x + id.y * lay.y + id.x] = out;
      return;
    }
  }
  put(64u, 7u);
  let a = vec3u(one.a); let b = vec3u(one.b);
  for (var c = 0u; c < 3u; c++) { put(a[c] >> 1u, 7u); put(b[c] >> 1u, 7u); }
  put(127u, 7u); put(127u, 7u); put(a.x & 1u, 1u); put(b.x & 1u, 1u);
  for (var i = 0u; i < 16u; i++) { put(whole[i], select(4u, 3u, i == 0u)); }
  blocks[lay.x + id.y * lay.y + id.x] = out;
}`;

/** Rows of texels sent and packed at a time: what the card does between two pictures of a walk without anybody noticing. */
const BAND = 512;

export class Squeezer {
  private mips: Record<'halve' | 'light', GPURenderPipeline>;
  private packer: GPUComputePipeline | null = null;
  private soft: GPUSampler;

  constructor(private device: GPUDevice) {
    const halve = device.createShaderModule({ code: MIPS });
    const make = (entryPoint: string) => device.createRenderPipeline({ layout: 'auto', vertex: { module: halve }, fragment: { module: halve, entryPoint, targets: [{ format: 'rgba8unorm' }] } });
    this.mips = { halve: make('halve'), light: make('light') };
    this.soft = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
    // Every desktop card knows BC7. Without it the picture stays as it is, only larger.
    if (device.features.has('texture-compression-bc')) this.packer = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: PACK }) } });
  }

  /** Pictures of one size, stacked if there are several. Sides must be whole blocks of 4, and halves of them too for as many `most` levels as there are to be. Alpha is not kept. */
  squeeze(images: ImageBitmap[], kind: 'halve' | 'light' = 'halve', most = 99): GPUTexture {
    const { small, work } = this.begin(images, kind, most);
    for (const one of work) while (!one.next().done);
    return small;
  }

  /** The same a little at a time, waiting for `rest` in between. */
  async gently(images: ImageBitmap[], kind: 'halve' | 'light', rest: () => Promise<unknown>): Promise<GPUTexture> {
    const { small, work } = this.begin(images, kind, 99);
    for (const one of work) while (!one.next().done) await rest();
    return small;
  }

  private begin(images: ImageBitmap[], kind: 'halve' | 'light', most: number): { small: GPUTexture; work: Generator<void, void>[] } {
    const { device, packer } = this, [{ width, height }] = images, format = packer ? 'bc7-rgba-unorm' as const : 'rgba8unorm' as const;
    let levels = 1;
    while (levels < most && (width >> levels) >= 4 && (height >> levels) >= 4 && !((width >> levels) % 4) && !((height >> levels) % 4)) levels++;
    const small = device.createTexture({ label: 'packed', size: [width, height, images.length], mipLevelCount: levels, format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    return { small, work: images.map((image, layer) => this.one(image, small, layer, levels, kind)) };
  }

  /** One picture, with a pause wherever there may be one. */
  private *one(image: ImageBitmap, small: GPUTexture, layer: number, levels: number, kind: 'halve' | 'light'): Generator<void, void> {
    const { device, packer } = this, size = [image.width, image.height], pipeline = this.mips[kind];
    const plain = device.createTexture({ label: 'plain', size, mipLevelCount: levels, format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT });
    for (let y = 0; y < size[1]; y += BAND) {
      device.queue.copyExternalImageToTexture({ source: image, origin: [0, y] }, { texture: plain, origin: [0, y] }, [size[0], Math.min(BAND, size[1] - y)]);
      if (y + BAND < size[1]) yield;
    }
    const views = Array.from({ length: levels }, (_, i) => plain.createView({ baseMipLevel: i, mipLevelCount: 1 }));
    let e = device.createCommandEncoder({ label: 'squeeze' });
    const send = () => { device.queue.submit([e.finish()]); e = device.createCommandEncoder({ label: 'squeeze' }); };
    for (let i = 1; i < levels; i++) {
      const p = e.beginRenderPass({ colorAttachments: [{ view: views[i], loadOp: 'clear', storeOp: 'store' }] });
      p.setPipeline(pipeline);
      p.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: views[i - 1] }, { binding: 1, resource: this.soft }] }));
      p.draw(3);
      p.end();
    }
    if (!packer) {
      views.forEach((_, i) => e.copyTextureToTexture({ texture: plain, mipLevel: i }, { texture: small, mipLevel: i, origin: [0, 0, layer] }, [size[0] >> i, size[1] >> i]));
      device.queue.submit([e.finish()]);
      plain.destroy();
      return;
    }
    let first = 0;
    const lays = views.map((_, i) => {
      const across = (size[0] >> i) / 4, down = (size[1] >> i) / 4, stride = Math.ceil(across / 16) * 16, lay = [first, stride, across, down];
      first += stride * down;
      return lay;
    });
    const blocks = device.createBuffer({ size: first * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }), spent: { destroy(): void }[] = [plain, blocks];
    if (size[1] > BAND) { send(); yield; }
    for (const [i, lay] of lays.entries()) for (let from = 0; from < lay[3]; from += BAND / 4) {
      const where = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(where, 0, new Uint32Array([...lay, from, 0, 0, 0]));
      spent.push(where);
      const pass = e.beginComputePass();
      pass.setPipeline(packer);
      pass.setBindGroup(0, device.createBindGroup({ layout: packer.getBindGroupLayout(0), entries: [{ binding: 0, resource: views[i] }, { binding: 1, resource: { buffer: blocks } }, { binding: 2, resource: { buffer: where } }] }));
      pass.dispatchWorkgroups(Math.ceil(lay[2] / 8), Math.ceil(Math.min(BAND / 4, lay[3] - from) / 8));
      pass.end();
      // The large ones in several goes; all small ones together.
      if (lay[2] * 4 > BAND) { send(); yield; }
    }
    lays.forEach(([at, stride, across, down], i) => e.copyBufferToTexture({ buffer: blocks, offset: at * 16, bytesPerRow: stride * 16 }, { texture: small, mipLevel: i, origin: [0, 0, layer] }, [across * 4, down * 4]));
    send();
    for (const x of spent) x.destroy();
  }
}
