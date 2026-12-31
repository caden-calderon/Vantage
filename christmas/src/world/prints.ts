import {
  BufferGeometry, CustomBlending, DoubleSide, Float32BufferAttribute, HalfFloatType, InstancedBufferGeometry, InstancedInterleavedBuffer, InterleavedBufferAttribute, LinearFilter, LinearMipmapLinearFilter, Mesh,
  NodeMaterial, OneFactor, OneMinusSrcAlphaFactor, OrthographicCamera, RGFormat, RenderTarget, RendererUtils, RepeatWrapping, Scene, Vector4, type WebGPURenderer,
} from 'three/webgpu';
import { attribute, outputStruct, sampler, texture, uniform, varying, vec4 } from 'three/tsl';
import { seeded } from '../core/random';
import { shader } from '../core/shader';
import { CELLS, bootSheet } from './boots';
import { D, W, mod, way } from './layout';
import { HINT, SPADE, type Stamp, clearedAt, earlier, shovelled } from './tracks';

/** Heights are kept from this far below the untouched snow, in metres. */
export const LOWEST = 0.16;
/** Three pictures of the trodden snow. Two are windows round the walker, in cells that are drawn again as they come into them; the last holds the whole tile, coarsely. */
export const SHARP = { side: 8, px: 2048, cells: 8 }, MIDDLE = { side: 64, px: 3072, cells: 8 };
const WIDE = { w: 14 * W, h: 14 * D, cell: 16 };
/** Metres to a side of the squares in which prints are looked up. */
const BIN = 4, ACROSS = W / BIN, DOWN = D / BIN;
/** Seconds for new snow to fill most of a fresh print. */
const FILLING = 1500;
const MOST_OWN = 2600, FLOATS = 8;
const reach = (s: Stamp) => (s.cell >= SPADE ? 0.5 * Math.hypot(0.22 * s.size * (1 + (s.wide ?? 0)), 0.42 * s.size) : 0.24 * s.size);
/** What was cleared first lies under everything; then the oldest. */
const rank = (s: Stamp) => (s.cell === SPADE ? -9 : s.born ?? -s.fill);

interface Map { target: RenderTarget; side: number; cells: number; px: number; held: Int32Array; stale: Set<number> }

/**
 * The snow's relief, pressed step by step, tyre by tyre. Red is height, green how dense and grey the snow has been trodden. Drawn on the GPU into pictures, so a print is only a line in a list:
 * it can age. The walker's own stay all night, and are there when the woods lead back.
 */
export class Prints {
  readonly sharp = this.window(SHARP);
  readonly middle = this.window(MIDDLE);
  readonly wide = this.target(WIDE.w, WIDE.h, 8);
  private sheet = bootSheet();
  private scene = new Scene();
  private camera = new OrthographicCamera();
  private frame = uniform(new Vector4(0, 0, 1, 1));
  private soften = uniform(0);
  private lines: InstancedInterleavedBuffer;
  private boots: InstancedBufferGeometry;
  private owned: { dispose(): void }[] = [];
  private shelf: Stamp[][] = Array.from({ length: ACROSS * DOWN }, () => []);
  private own: Stamp[] = [];
  private staleWide = new Set<number>();
  private started = false;
  private tick = 0;
  private rand = seeded(7);

  constructor(world: Parameters<typeof earlier>[0]) {
    const dug = shovelled(world);
    for (const s of dug) this.shelve(s);
    const old = [...earlier(world).map((s) => this.shallow(s)), ...dug];
    for (const s of old) if (!dug.includes(s)) this.shelve(s);
    this.lines = new InstancedInterleavedBuffer(new Float32Array(Math.max(30000, old.length * 1.3) * FLOATS), FLOATS);
    const corners = [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, -1, 0, 1, 1, 0, -1, 1, 0];
    this.boots = new InstancedBufferGeometry();
    this.boots.setAttribute('position', new Float32BufferAttribute(corners, 3));
    this.boots.setAttribute('place', new InterleavedBufferAttribute(this.lines, 4, 0));
    this.boots.setAttribute('sort', new InterleavedBufferAttribute(this.lines, 4, 4));
    const blank = new BufferGeometry();
    blank.setAttribute('position', new Float32BufferAttribute(corners, 3));

    const corner = attribute('position', 'vec3'), place = attribute('place', 'vec4'), sort = attribute('sort', 'vec4');
    const at = shader(`
fn stampAt(corner: vec3f, place: vec4f, sort: vec4f, frame: vec4f) -> vec4f {
  let q = corner.xy * vec2f(0.11, 0.21) * abs(place.w) * vec2f(1.0 + sort.w, 1.0);
  let c = cos(place.z); let s = sin(place.z);
  let x = place.x + c * q.x - s * q.y;
  let z = place.y - s * q.x - c * q.y;
  return vec4f(2.0 * (x - frame.x) / frame.z - 1.0, 1.0 - 2.0 * (z - frame.y) / frame.w, 0.5, 1.0);
}`)({ corner, place, sort, frame: this.frame });
    const uv = shader<'vec2'>(`
fn stampUv(corner: vec3f, place: vec4f, sort: vec4f) -> vec2f {
  let q = vec2f(corner.x * sign(place.w), corner.y) * 0.49 + 0.5;
  let cell = floor(sort.x);
  return (q + vec2f(cell % 4.0, floor(cell / 4.0))) / vec2f(4.0, 2.0);
}`)({ corner, place, sort });
    const sheet = texture(this.sheet);
    const pressed = shader(`
fn pressed(uv: vec2f, sort_: vec4f, place: vec4f, sheet: texture_2d<f32>, smp: sampler, soften: f32) -> vec4f {
  // Behind the point of the picture's number: how deep it had been cleared before this foot came down.
  let base = fract(sort_.x); let sort = vec4f(floor(sort_.x), sort_.yzw);
  let fill = sort.y; let left = 1.0 - fill;
  if (sort.x > ${HINT - 0.5}) { return vec4f(0.0, 0.006, 0.0, 0.0); }
  if (sort.x > 7.5) {
    // One push of a shovel: straight sides that crumble a little, a floor scraped along its way, a low ridge where it let snow slip past.
    let o = (fract(uv * vec2f(4.0, 2.0)) - 0.5) / 0.49; let half_ = vec2f(0.11 * (1.0 + sort.w), 0.21) * abs(place.w);
    let lot_ = fract(place.xy * vec2f(3.17, 5.31)); let p = o * half_;
    let n = textureSampleLevel(sheet, smp, vec2f(3.1, 1.1) * vec2f(0.25, 0.5) + fract(lot_ + p * vec2f(1.9, 1.1)) * vec2f(0.2, 0.4), 1.0).r - 0.5;
    let streak = textureSampleLevel(sheet, smp, vec2f(3.1, 1.1) * vec2f(0.25, 0.5) + fract(lot_.yx + p * vec2f(3.1, 0.22)) * vec2f(0.2, 0.4), 1.0).r - 0.5;
    let e = (1.0 - abs(o)) * half_;
    let c = smoothstep(0.0, 0.022, e.x + 0.012 * n) * smoothstep(0.0, min(0.07, half_.y * 0.4), e.y + 0.02 * n);
    let d = sort.z + 0.006 * o.y - 0.012 * streak * left - 0.010 * smoothstep(0.03, 0.0, e.x) * (0.5 + n) - 0.012 * fill * (0.5 + n);
    let bare = smoothstep(fill - 0.32, fill + 0.32, 0.5 + 0.7 * n + 0.6 * streak);
    return vec4f(c * (${LOWEST} - d), c * bare, 0.0, c);
  }
  // New snow rounds a print off before it hides it.
  let blur = 0.0016 + fill * 0.009;
  // No two feet go down alike: each hole bends and bulges its own way, in one or two slow curves. Quick ones would make a screw of it.
  let own = fract(sort.w * 7.31 + sort.y * 13.7 + sort.z * 311.0) * 6.283; let in_ = fract(uv * vec2f(4.0, 2.0));
  let slow = vec2f(sin(in_.y * 5.3 + own) + 0.45 * sin(in_.y * 11.9 + own * 2.3), sin(in_.x * 4.1 + own * 1.7) + 0.4 * sin(in_.y * 8.3 + own * 3.1));
  let q = uv + slow * vec2f(0.0055, 0.005) * smoothstep(0.02, 0.07, sort.z);
  // A hole in powder has no sharp lip.
  let bias = fill * soften + 0.7 * smoothstep(0.03, 0.09, sort.z);
  let s = 0.25 * (textureSampleBias(sheet, smp, q + vec2f(blur, blur * 0.3), bias) + textureSampleBias(sheet, smp, q + vec2f(-blur * 0.3, blur), bias)
    + textureSampleBias(sheet, smp, q - vec2f(blur, blur * 0.3), bias) + textureSampleBias(sheet, smp, q - vec2f(-blur * 0.3, blur), bias));
  // Snow pushed aside by an arm or a body, not trodden: a smooth hollow.
  if (sort.x > 6.5 && sort.z > 0.05) { let o = (fract(uv * vec2f(4.0, 2.0)) - 0.5) / vec2f(0.44, 0.46); let c = 1.0 - smoothstep(0.15, 1.0, length(o) + 0.08 * (s.r - 0.5)); return vec4f(c * (${LOWEST} - base - sort.z * left * (0.97 + 0.06 * s.r)), 0.1 * c * left, 0.0, c); }
  // Tread shows on a hard floor. In deep snow a boot leaves a hole, and what fell in from its rim.
  let deep = smoothstep(0.03, 0.09, sort.z);
  let cover = min(1.0, s.g * mix(1.0, 0.6, fill));
  // Deep holes slump: the walls lean in, and the floor is what fell from them.
  let hole = mix(s.g, s.g * s.g * (0.55 + 0.45 * s.g), deep);
  let h = -hole * sort.z * (1.0 - s.r * mix(0.45, 0.12, deep)) * left + s.b * select(mix(0.016, 0.034, deep), sort.z, abs(sort.x - 5.0) < 0.5) * left;
  return vec4f(cover * (${LOWEST} - base) + h, s.a * s.g * pow(left, 1.4), 0.0, cover);
}`)({ uv: varying(uv), sort_: varying(sort), place: varying(place), sheet, smp: sampler(sheet), soften: this.soften });
    // three would cut the output down to the map's two channels; as a struct it keeps the alpha that blending reads.
    const paint = (vertex: unknown, fragment: unknown) => {
      const m = new NodeMaterial();
      m.vertexNode = vertex as never; m.fragmentNode = outputStruct(fragment as never) as never;
      m.transparent = true; m.depthTest = m.depthWrite = false; m.side = DoubleSide;
      m.blending = CustomBlending; m.blendSrc = OneFactor; m.blendDst = OneMinusSrcAlphaFactor;
      return m;
    };
    const clean = paint(vec4(corner, 1), vec4(LOWEST, 0, 0, 1)), stamps = paint(at, pressed);
    [new Mesh(blank, clean), new Mesh(this.boots, stamps)].forEach((m, i) => { m.frustumCulled = false; m.renderOrder = i; this.scene.add(m); });
    this.owned.push(this.sharp.target, this.middle.target, this.wide, this.sheet, this.boots, blank, clean, stamps);
  }

  private target(w: number, h: number, sharp: number): RenderTarget {
    const t = new RenderTarget(w, h, { format: RGFormat, type: HalfFloatType, depthBuffer: false, generateMipmaps: true, magFilter: LinearFilter, minFilter: LinearMipmapLinearFilter, anisotropy: sharp });
    t.texture.wrapS = t.texture.wrapT = RepeatWrapping;
    t.scissorTest = true;
    return t;
  }
  private window(o: typeof SHARP): Map { return { target: this.target(o.px, o.px, 8), ...o, held: new Int32Array(o.cells * o.cells).fill(-1), stale: new Set() }; }

  private bins(s: Stamp, use: (bin: number) => void): void {
    const r = reach(s);
    for (let i = Math.floor((s.x - r) / BIN); i <= Math.floor((s.x + r) / BIN); i++) for (let j = Math.floor((s.z - r) / BIN); j <= Math.floor((s.z + r) / BIN); j++) use(mod(j, DOWN) * ACROSS + mod(i, ACROSS));
  }
  private shelve(s: Stamp): void { this.bins(s, (b) => this.shelf[b].push(s)); }

  /** One cell snowed over, and every print on it pressed again. */
  private draw(renderer: WebGPURenderer, target: RenderTarget, x: number, z: number, side: number, px: [number, number, number, number], now: number, soften: number, last: boolean, prints?: Stamp[]): void {
    const a = this.lines.array as Float32Array, room = a.length / FLOATS, some = prints ?? this.within(x, z, side), cx = x + side / 2, cz = z + side / 2;
    let n = 0;
    for (const s of some) {
      const r = reach(s), sx = cx + way(cx, s.x, W), sz = cz + way(cz, s.z, D);
      if (n >= room || Math.abs(sx - cx) > side / 2 + r || Math.abs(sz - cz) > side / 2 + r) continue;
      const fill = s.born === undefined ? s.fill : Math.min(0.8, (0.8 * (now - s.born)) / FILLING);
      a.set([sx, sz, s.heading, s.size * s.mirror, s.cell + (s.base ?? 0), fill, s.depth, s.wide ?? 0], n++ * FLOATS);
    }
    this.boots.instanceCount = n;
    this.lines.clearUpdateRanges();
    this.lines.addUpdateRange(0, Math.max(1, n) * FLOATS);
    this.lines.needsUpdate = true;
    this.frame.value.set(x, z, side, side);
    this.soften.value = soften;
    target.viewport.set(...px); target.scissor.set(...px);
    target.texture.mipmapsAutoUpdate = last;
    renderer.setRenderTarget(target);
    renderer.render(this.scene, this.camera);
  }

  /** Oldest first, so that later feet press on earlier ones. */
  private within(x: number, z: number, side: number): Stamp[] {
    const out = new Set<Stamp>();
    for (let i = Math.floor((x - 0.3) / BIN); i <= Math.floor((x + side + 0.3) / BIN); i++) for (let j = Math.floor((z - 0.3) / BIN); j <= Math.floor((z + side + 0.3) / BIN); j++) for (const s of this.shelf[mod(j, DOWN) * ACROSS + mod(i, ACROSS)]) out.add(s);
    return [...out].sort((a, b) => rank(a) - rank(b));
  }

  /** Where the way has been cleared nobody sinks in: a print lies on its floor, shallow. */
  private shallow(s: Stamp): Stamp {
    const b = mod(Math.floor(s.z / BIN), DOWN) * ACROSS + mod(Math.floor(s.x / BIN), ACROSS), base = clearedAt(this.shelf[b], s.x, s.z);
    return base ? { ...s, base, depth: Math.min(s.depth, 0.006 + 0.12 * s.depth) } : s;
  }

  /** `deep`: how far a boot sinks here, in metres. */
  add(s: { x: number; z: number; heading: number; left: boolean; size?: number }, deep: number): void {
    const r = this.rand, stamp: Stamp = { x: s.x, z: s.z, heading: s.heading + (s.left ? 0.1 : -0.1) + (r() - 0.5) * 0.12, size: (s.size ?? 1) * (1.02 + deep * 1.2), mirror: s.left ? -1 : 1, cell: 0, fill: 0, depth: deep * (0.9 + 0.2 * r()), born: performance.now() / 1000 };
    const on = this.shallow(stamp);
    this.press(on);
    if (on.base) deep = 0;
    // Lifted out again, the boot drags a little snow along.
    if (deep > 0.05) this.press({ ...stamp, x: s.x - Math.sin(s.heading) * 0.13, z: s.z - Math.cos(s.heading) * 0.13, cell: CELLS.scuff, size: 0.75 * (s.size ?? 1), depth: deep * 0.4 });
    while (this.own.length > MOST_OWN) {
      const gone = this.own.shift()!;
      this.bins(gone, (b) => { const i = this.shelf[b].indexOf(gone); if (i >= 0) this.shelf[b].splice(i, 1); });
      this.touch(gone);
    }
  }
  private press(s: Stamp): void { this.own.push(s); this.shelve(s); this.touch(s); }
  private touch(s: Stamp): void {
    const r = reach(s);
    for (const m of [this.sharp, this.middle]) {
      const c = m.side / m.cells;
      for (const x of [s.x - r, s.x + r]) for (const z of [s.z - r, s.z + r]) m.stale.add(mod(Math.floor(z / c), D / c) * 4096 + mod(Math.floor(x / c), W / c));
    }
    for (const x of [s.x - r, s.x + r]) for (const z of [s.z - r, s.z + r]) this.staleWide.add(mod(Math.floor(z / WIDE.cell), D / WIDE.cell) * 64 + mod(Math.floor(x / WIDE.cell), W / WIDE.cell));
  }

  /** Keep the windows round the walker, and let prints age. */
  follow(renderer: WebGPURenderer, x: number, z: number): void {
    const now = performance.now() / 1000, jobs: (() => void)[] = [], state = RendererUtils.resetRendererState(renderer, {} as never);
    renderer.autoClear = false;
    if (!this.started) {
      // Once, cell by cell, the whole tile.
      const k = WIDE.w / W * WIDE.cell, all: [number, number][] = [];
      for (let j = 0; j < D / WIDE.cell; j++) for (let i = 0; i < W / WIDE.cell; i++) all.push([i, j]);
      all.forEach(([i, j], n) => this.draw(renderer, this.wide, i * WIDE.cell, j * WIDE.cell, WIDE.cell, [i * k, j * k, k, k], now, 0, n === all.length - 1));
      this.staleWide.clear();
      this.started = true;
    }
    for (const m of [this.sharp, this.middle]) {
      const c = m.side / m.cells, px = m.px / m.cells, fx = Math.round(x / c) - m.cells / 2, fz = Math.round(z / c) - m.cells / 2, redo: [number, number][] = [];
      for (let i = fx; i < fx + m.cells; i++) for (let j = fz; j < fz + m.cells; j++) {
        const slot = mod(j, m.cells) * m.cells + mod(i, m.cells), id = mod(j, D / c) * 4096 + mod(i, W / c);
        if (m.held[slot] !== id || m.stale.has(id)) { redo.push([i, j]); m.held[slot] = id; }
      }
      m.stale.clear();
      redo.forEach(([i, j], n) => jobs.push(() => this.draw(renderer, m.target, i * c, j * c, c, [mod(i, m.cells) * px, mod(j, m.cells) * px, px, px], now, m === this.sharp ? 1.5 : 0.5, n === redo.length - 1)));
    }
    // The whole tile catches up slowly, a stretch with new prints in it at a time.
    if (++this.tick % 45 === 0 && this.staleWide.size) {
      const id = this.staleWide.values().next().value as number, i = id % 64, j = Math.floor(id / 64), k = (WIDE.w / W) * WIDE.cell;
      this.staleWide.delete(id);
      jobs.push(() => this.draw(renderer, this.wide, i * WIDE.cell, j * WIDE.cell, WIDE.cell, [i * k, j * k, k, k], now, 0, true));
    }
    for (const j of jobs) j();
    RendererUtils.restoreRendererState(renderer, state);
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
