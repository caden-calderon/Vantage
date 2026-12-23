import {
  BufferGeometry, CustomBlending, DataTexture, DoubleSide, Float32BufferAttribute, InstancedBufferGeometry, InstancedInterleavedBuffer,
  InterleavedBufferAttribute, LinearFilter, LinearMipmapLinearFilter, Mesh, NodeMaterial, OneFactor, OneMinusSrcAlphaFactor, OrthographicCamera, RGFormat, RenderTarget, RendererUtils,
  RepeatWrapping, Scene, type Texture, Vector4, type WebGPURenderer,
} from 'three/webgpu';
import { attribute, outputStruct, sampler, texture, uniform, varying, vec4 } from 'three/tsl';
import { seeded } from '../../core/random';
import { shader } from '../../core/shader';
import type { Step } from '../../core/walker';
import { CELLS, bootSheet } from './boots';
import { HALF_WIDTH, SWELL, WRAP } from './layout';

/** Heights are stored in a byte: from this far below the untouched snow, over this range, in metres. */
export const LOWEST = 0.045, RANGE = 0.064;

/** The sharp map is a window of the deck around the walker, in strips that are redrawn as it moves; the far one holds a whole swell. */
const NEAR = { w: 2048, h: 3072, strips: 16 }, FAR = { w: 1024, h: 4096, strips: 64 };
const STRIP = SWELL / 256, FAR_STRIP = SWELL / FAR.strips;
export const NEAR_LENGTH = STRIP * NEAR.strips;
/** How far off the walker's own prints are quietly snowed over, before the same stretch of deck comes round again. */
const FORGET = 66;
/** Seconds for new snow to fill most of a fresh print. */
const FILLING = 420;
const MOST_OWN = 1500, FLOATS = 8;

interface Stamp { x: number; z: number; heading: number; size: number; mirror: number; cell: number; fill: number; depth: number; born?: number }

/** What the deck reads. It travels as a texture's subclass because that is what the scene hands from here to there. */
export class PrintMaps extends DataTexture {
  constructor(readonly near: Texture, readonly far: Texture) { super(new Uint8Array(4), 1, 1); }
}

const mod = (a: number, n: number) => ((a % n) + n) % n;

/** Everyone who crossed before you: the oldest first, nearly snowed in. */
function visitors(): Stamp[] {
  const rand = seeded(91), out: Stamp[] = [];
  const normal = () => (rand() + rand() + rand() + rand() - 2) * 1.73;
  const boot = () => {
    const cell = 2 + Math.floor(rand() * 4), small = cell === 5 ? 0.88 : 1;
    return { cell, size: small * (0.92 + rand() * 0.18), depth: 0.02 + 0.012 * rand(), toes: 0.06 + rand() * 0.16, stance: 0.065 + rand() * 0.05 };
  };
  const press = (b: ReturnType<typeof boot>, x: number, z: number, heading: number, left: boolean, fill: number) => {
    if (Math.abs(x) > 2.95) return;
    const f = Math.min(0.93, Math.max(0, fill + (rand() - 0.5) * 0.14));
    out.push({ x, z, heading: heading + (left ? b.toes : -b.toes) + normal() * 0.05, size: b.size, mirror: left ? -1 : 1, cell: b.cell, fill: f, depth: b.depth * (0.85 + 0.3 * rand()) });
    if (rand() < 0.13) out.push({ x: x + normal() * 0.05, z: z + normal() * 0.05, heading: heading + normal() * 0.3, size: 0.8 + rand() * 0.6, mirror: rand() < 0.5 ? 1 : -1, cell: CELLS.scuff, fill: f, depth: 0.012 });
  };
  // Lanes worn down by many feet that no longer show one by one.
  for (let i = 0; i < 900; i++) {
    const x = normal() * 1.05;
    if (Math.abs(x) < 2.6) out.push({ x, z: rand() * SWELL, heading: rand() * 6.3, size: 1.4 + rand() * 2.2, mirror: 1, cell: CELLS.patch, fill: rand() * 0.6, depth: 0.017 });
  }
  // Walking the length of the bridge, alone or two by two.
  for (let t = 0; t < 48; t++) {
    const way = rand() < 0.5 ? 1 : -1, pair = rand() < 0.4 ? 2 : 1, middle = normal() * 0.95;
    const fill = t < 11 ? 0.08 + rand() * 0.3 : 0.4 + 0.5 * rand() ** 0.8;
    const a = 0.15 + rand() * 0.35, b = rand() * 0.2, pa = rand() * 6.3, pb = rand() * 6.3, na = 1 + Math.floor(rand() * 3), nb = 5 + Math.floor(rand() * 6);
    for (let who = 0; who < pair; who++) {
      const shoe = boot(), steps = Math.round(SWELL / (0.58 + rand() * 0.2)), from = rand() * SWELL;
      // Some turn back or are lost under other feet part of the way.
      const seen = rand() < 0.6 ? steps : Math.floor(steps * (0.25 + 0.5 * rand()));
      for (let i = 0; i < seen; i++) {
        const z = from + (way * i * SWELL) / steps + normal() * 0.02, left = i % 2 === 0, k = (2 * Math.PI) / SWELL;
        const x = middle + a * Math.sin(k * na * z + pa) + b * Math.sin(k * nb * z + pb) + who * 0.62;
        const drift = a * k * na * Math.cos(k * na * z + pa) + b * k * nb * Math.cos(k * nb * z + pb);
        const heading = way > 0 ? Math.PI + Math.atan(drift) : Math.atan(drift);
        const side = left ? -shoe.stance : shoe.stance;
        press(shoe, x + Math.cos(heading) * side + normal() * 0.012, z - Math.sin(heading) * side, heading, left, fill);
      }
    }
  }
  // Crossing from one railing to the other to look over it.
  for (let t = 0; t < 26; t++) {
    const shoe = boot(), way = rand() < 0.5 ? 1 : -1, slant = (0.25 + rand() * 1.1) * (rand() < 0.5 ? 1 : -1), fill = 0.1 + 0.8 * rand();
    const heading = (way > 0 ? -Math.PI / 2 : Math.PI / 2) + slant, pace = 0.6 + rand() * 0.12;
    let x = -way * 2.7, z = rand() * SWELL;
    for (let i = 0; Math.abs(x) < 2.8 && i < 40; i++, x -= Math.sin(heading) * pace, z -= Math.cos(heading) * pace) {
      const left = i % 2 === 0, side = left ? -shoe.stance : shoe.stance;
      press(shoe, x + Math.cos(heading) * side, z - Math.sin(heading) * side, heading, left, fill);
    }
  }
  // Stopping for a photograph: feet shuffled on the spot, in the middle or at the railing.
  for (let t = 0; t < 40; t++) {
    const rail = rand() < 0.55, x = rail ? (rand() < 0.5 ? -1 : 1) * (2.3 + rand() * 0.35) : normal() * 0.9, z = rand() * SWELL;
    const shoe = boot(), fill = 0.15 + 0.7 * rand(), facing = rail ? -Math.sign(x) * (Math.PI / 2) : rand() * 6.3, n = 7 + Math.floor(rand() * 16);
    out.push({ x, z, heading: rand() * 6.3, size: 2 + rand(), mirror: 1, cell: CELLS.patch, fill, depth: 0.014 });
    for (let i = 0; i < n; i++) press(shoe, x + normal() * 0.24, z + normal() * 0.3, facing + normal() * 0.6, i % 2 === 0, fill);
  }
  for (const s of out) s.z = mod(s.z, SWELL);
  return out.sort((a, b) => b.fill - a.fill);
}

/**
 * The snow's relief, pressed boot by boot. Red is height, green how dense and grey the snow has been trodden.
 * Boots are drawn on the GPU into two maps, so a print is only a line in a list: it can age, and be taken back.
 */
export class Footprints {
  readonly texture: PrintMaps;
  private near = this.map(NEAR.w, NEAR.h);
  private far = this.map(FAR.w, FAR.h);
  private sheet = bootSheet();
  private scene = new Scene();
  private camera = new OrthographicCamera();
  private window = uniform(new Vector4(0, 1, 0, 0));
  private lines: InstancedInterleavedBuffer;
  private boots: InstancedBufferGeometry;
  private owned: { dispose(): void }[] = [];

  private old = visitors();
  /** The earlier prints touching each strip of the swell. */
  private shelf: Stamp[][] = Array.from({ length: SWELL / STRIP }, () => []);
  private own: Stamp[] = [];
  private held = new Array<number>(NEAR.strips).fill(-1);
  private stale = new Set<number>();
  private staleFar = new Set<number>();
  private started = false;
  private frame = 0;
  private turn = 0;
  private rand = seeded(7);

  constructor() {
    this.texture = new PrintMaps(this.near.texture, this.far.texture);
    const n = this.shelf.length;
    for (const s of this.old) {
      const r = reach(s);
      for (let k = Math.floor((s.z - r) / STRIP); k <= Math.floor((s.z + r) / STRIP); k++) this.shelf[mod(k, n)].push(s);
    }

    const most = this.old.length + MOST_OWN * 2 + 200;
    this.lines = new InstancedInterleavedBuffer(new Float32Array(most * FLOATS), FLOATS);
    const corners = [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, -1, 0, 1, 1, 0, -1, 1, 0];
    this.boots = new InstancedBufferGeometry();
    this.boots.setAttribute('position', new Float32BufferAttribute(corners, 3));
    this.boots.setAttribute('place', new InterleavedBufferAttribute(this.lines, 4, 0));
    this.boots.setAttribute('sort', new InterleavedBufferAttribute(this.lines, 4, 4));
    const blank = new BufferGeometry();
    blank.setAttribute('position', new Float32BufferAttribute(corners, 3));

    const corner = attribute('position', 'vec3'), place = attribute('place', 'vec4'), sort = attribute('sort', 'vec4');
    const at = shader(`
fn stampAt(corner: vec3f, place: vec4f, sort: vec4f, window: vec4f) -> vec4f {
  let q = corner.xy * vec2f(0.11, 0.21) * abs(place.w);
  let c = cos(place.z); let s = sin(place.z);
  let x = place.x + c * q.x - s * q.y;
  let z = place.y - s * q.x - c * q.y;
  return vec4f(x / ${HALF_WIDTH.toFixed(3)}, 1.0 - 2.0 * (z - window.x) / window.y, 0.5, 1.0);
}`)({ corner, place, sort, window: this.window });
    const uv = shader<'vec2'>(`
fn stampUv(corner: vec3f, place: vec4f, sort: vec4f) -> vec2f {
  let q = vec2f(corner.x * sign(place.w), corner.y) * 0.49 + 0.5;
  return (q + vec2f(sort.x % 4.0, floor(sort.x / 4.0))) / vec2f(4.0, 2.0);
}`)({ corner, place, sort });
    const sheet = texture(this.sheet);
    const pressed = shader(`
fn pressed(uv: vec2f, sort: vec4f, sheet: texture_2d<f32>, smp: sampler, window: vec4f) -> vec4f {
  let fill = sort.y; let left = 1.0 - fill;
  // New snow rounds a print off before it hides it.
  let blur = fill * 0.006;
  let bias = fill * window.z;
  let s = 0.25 * (textureSampleBias(sheet, smp, uv + vec2f(blur, blur * 0.3), bias) + textureSampleBias(sheet, smp, uv + vec2f(-blur * 0.3, blur), bias)
    + textureSampleBias(sheet, smp, uv - vec2f(blur, blur * 0.3), bias) + textureSampleBias(sheet, smp, uv - vec2f(-blur * 0.3, blur), bias));
  let cover = s.g * mix(1.0, 0.6, fill);
  let h = -s.g * sort.z * (1.0 - 0.45 * s.r) * left + s.b * 0.016 * left;
  return vec4f((cover * ${LOWEST} + h) / ${RANGE}, s.a * s.g * pow(left, 1.4), 0.0, cover);
}`)({ uv: varying(uv), sort: varying(sort), sheet, smp: sampler(sheet), window: this.window });

    // three would cut the output down to the map's two channels; as a struct it keeps the alpha that blending reads.
    const paint = (vertex: unknown, fragment: unknown) => {
      const m = new NodeMaterial();
      m.vertexNode = vertex as never; m.fragmentNode = outputStruct(fragment as never) as never;
      m.transparent = true; m.depthTest = m.depthWrite = false; m.side = DoubleSide;
      m.blending = CustomBlending; m.blendSrc = OneFactor; m.blendDst = OneMinusSrcAlphaFactor;
      return m;
    };
    const clean = paint(vec4(corner, 1), vec4(LOWEST / RANGE, 0, 0, 1)), stamps = paint(at, pressed);
    [new Mesh(blank, clean), new Mesh(this.boots, stamps)].forEach((m, i) => { m.frustumCulled = false; m.renderOrder = i; this.scene.add(m); });
    this.owned.push(this.near, this.far, this.sheet, this.boots, blank, clean, stamps, this.texture);
  }

  private map(w: number, h: number): RenderTarget {
    const t = new RenderTarget(w, h, { format: RGFormat, depthBuffer: false, generateMipmaps: true, magFilter: LinearFilter, minFilter: LinearMipmapLinearFilter, anisotropy: 8 });
    t.texture.wrapT = RepeatWrapping;
    return t;
  }

  /** Snow one strip over and press every print on it again. `row` and `rows` say where it lies in the map. */
  private draw(renderer: WebGPURenderer, map: RenderTarget, z: number, length: number, row: number, rows: number, prints: Stamp[], now: number, last: boolean): void {
    const a = this.lines.array as Float32Array, middle = z + length / 2, room = a.length / FLOATS;
    let n = 0;
    const put = (s: Stamp, at: number) => {
      if (n >= room) return;
      const fill = s.born === undefined ? s.fill : Math.min(0.8, (0.8 * (now - s.born)) / FILLING);
      a.set([s.x, at, s.heading, s.size * s.mirror, s.cell, fill, s.depth, 0], n++ * FLOATS);
    };
    for (const list of [prints, this.own]) for (const s of list) {
      const at = s.z + Math.round((middle - s.z) / SWELL) * SWELL, r = reach(s);
      if (Math.abs(at - middle) < length / 2 + r) put(s, at);
      // A whole swell in one go: what hangs over one end also shows at the other.
      if (length === SWELL && Math.abs(at - middle) > length / 2 - r) put(s, at - Math.sign(at - middle) * SWELL);
    }
    this.boots.instanceCount = n;
    this.lines.clearUpdateRanges();
    this.lines.addUpdateRange(0, n * FLOATS);
    this.lines.needsUpdate = true;
    // The far map's texels are too coarse to need the extra softening.
    this.window.value.set(z, length, map === this.near ? 1.5 : 0, 0);
    map.viewport.set(0, row, map.width, rows);
    map.texture.mipmapsAutoUpdate = last;
    renderer.setRenderTarget(map);
    renderer.render(this.scene, this.camera);
  }

  add(_renderer: WebGPURenderer, s: Step): void {
    if (Math.abs(s.x) > HALF_WIDTH) return;
    const r = this.rand;
    this.press({ x: s.x, z: s.z, heading: s.heading + (s.left ? 0.1 : -0.1) + (r() - 0.5) * 0.12, size: s.bare ? 0.98 : 1.02, mirror: s.left ? -1 : 1, cell: s.bare ? CELLS.bare : 0, fill: 0, depth: 0.029 + 0.005 * r(), born: performance.now() / 1000 });
    if (this.own.length > MOST_OWN) this.drop(0);
  }

  private press(s: Stamp): void { this.own.push(s); this.touch(s); }
  private drop(i: number): void { this.touch(this.own.splice(i, 1)[0]); }
  private touch(s: Stamp): void {
    const r = reach(s), n = this.shelf.length;
    for (const z of [s.z - r, s.z + r]) { this.stale.add(mod(Math.floor(z / STRIP), n)); this.staleFar.add(mod(Math.floor(z / FAR_STRIP), FAR.strips)); }
  }

  /** Keep the sharp map around the walker, let prints age, and give back the snow under those left far behind. */
  follow(renderer: WebGPURenderer, z: number): void {
    const now = performance.now() / 1000, n = this.shelf.length;
    const gone = this.own.findIndex((s) => Math.abs(z - s.z - Math.round((z - s.z) / WRAP) * WRAP) > FORGET);
    if (gone >= 0) this.drop(gone);

    const first = Math.round(z / STRIP) - NEAR.strips / 2, redo: number[] = [];
    // Every so often one strip is drawn again with its prints a little fuller.
    if (this.own.length && ++this.frame % 20 === 0) this.stale.add(mod(first + (this.turn = (this.turn + 1) % NEAR.strips), n));
    // The far map catches up more slowly, a stretch with your prints in it at a time.
    if (this.own.length && this.frame % 90 === 0) this.staleFar.add(mod(Math.floor(this.own[(this.frame / 90) * 3 % this.own.length].z / FAR_STRIP), FAR.strips));
    for (let k = first; k < first + NEAR.strips; k++) {
      const slot = mod(k, NEAR.strips), strip = mod(k, n);
      if (this.held[slot] !== strip || this.stale.has(strip)) { redo.push(k); this.held[slot] = strip; }
    }
    this.stale.clear();
    if (!redo.length && !this.staleFar.size && this.started) return;

    const state = RendererUtils.resetRendererState(renderer, {} as never);
    renderer.autoClear = false;
    if (!this.started) this.draw(renderer, this.far, 0, SWELL, 0, FAR.h, this.old, now, true);
    else {
      const far = [...this.staleFar], q = FAR_STRIP / STRIP, rows = FAR.h / FAR.strips;
      far.forEach((k, i) => {
        const prints = new Set<Stamp>();
        for (let j = 0; j < q; j++) for (const s of this.shelf[k * q + j]) prints.add(s);
        this.draw(renderer, this.far, k * FAR_STRIP, FAR_STRIP, k * rows, rows, [...prints].sort((a, b) => b.fill - a.fill), now, i === far.length - 1);
      });
    }
    this.staleFar.clear();
    this.started = true;
    const rows = NEAR.h / NEAR.strips;
    redo.forEach((k, i) => this.draw(renderer, this.near, k * STRIP, STRIP, mod(k, NEAR.strips) * rows, rows, this.shelf[mod(k, n)], now, i === redo.length - 1));
    RendererUtils.restoreRendererState(renderer, state);
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}

function reach(s: Stamp): number { return 0.24 * s.size; }
