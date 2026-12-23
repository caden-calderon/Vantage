import { Box3, type BufferGeometry, ExternalTexture, Frustum, Group, InstancedMesh, LinearMipmapLinearFilter, Matrix4, type NodeMaterial, type PerspectiveCamera, type Texture, type Vector3 } from 'three/webgpu';
import { Squeezer } from '../../core/squeeze';
import { loadStone } from '../../core/stone';
import { RAIL_KINDS, lionOf, postAt, railOf, standLion, standRail, toward } from './bays';
import { type Grit, makeGrit } from './grit';
import { BAY, RAIL_X, deckHeight } from './layout';

/** Sculpted stone from tools/, with its light baked in: close and middle versions drawn with a texture, distant ones coloured by vertex. */
/** `more`: a railing's picture of the other hills' lights; lions have those on their corners. */
export interface Carving { shapes: Partial<Record<Level, BufferGeometry>>; light: Texture; more: Texture | null }
export interface Carvings { lions: Carving[]; rails: Carving[]; grit: Grit }

const LIONS = ['ball', 'pinned', 'climber', 'roar', 'rider', 'calm', 'pair', 'gazer'];
const RAILS = Array.from({ length: RAIL_KINDS }, (_, i) => `rail_${i + 1}`);
/** Bays drawn either way. */
const REACH = 62;
/** Where each version dissolves in and out, in metres along the bridge from the eye: [in from, in by, out from, out by]. */
export type Band = [number, number, number, number];
const BANDS: Record<'near' | 'mid' | 'far' | 'speck', Band> = { near: [-2, -1, 5, 7.5], mid: [5, 7.5, 24, 32], far: [24, 32, 46, 58], speck: [46, 58, 900, 901] };
type Level = keyof typeof BANDS;
const LEVELS = Object.keys(BANDS) as Level[];

/** PROTOTYPE: only these have their other lights baked, so they stand in for all. */
const READY = ['ball', 'calm', 'rail_1'];

async function load(name: string, squeezer: Promise<Squeezer>): Promise<Carving> {
  const base = `${import.meta.env.BASE_URL}carved/${name}`;
  const picture = (file: string) => fetch(`${file}.avif`).then((r) => { if (!r.ok) throw new Error(`${file}: ${r.status}`); return r.blob(); })
    .then((b) => createImageBitmap(b, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }));
  const [shapes, image, second, press] = await Promise.all([loadStone(`${base}.stone`), picture(base), RAILS.includes(name) ? picture(`${base}_more`) : null, squeezer]);
  const pack = (from: ImageBitmap, levels?: number) => {
    const squeezed = press.squeeze(from, levels), t = new ExternalTexture(squeezed);
    from.close();
    t.addEventListener('dispose', () => squeezed.destroy());
    t.minFilter = LinearMipmapLinearFilter;
    t.anisotropy = 8;
    return t;
  };
  return { shapes, light: pack(image), more: second && pack(second, 4) };
}

/** `device` may still be on its way: the files are fetched meanwhile. */
export async function loadCarvings(device: Promise<GPUDevice>): Promise<Carvings> {
  const squeezer = device.then((d) => new Squeezer(d)), all = (names: string[]) => Promise.all(names.map((n) => load(n, squeezer)));
  const [lions, rails, grit] = await Promise.all([all(LIONS.filter((n) => READY.includes(n))), all(RAILS.filter((n) => READY.includes(n))), device.then(makeGrit)]);
  return { lions, rails, grit };
}

const NOWHERE = new Matrix4().makeScale(0, 0, 0);

/** `band` is null for stone that is all there: a material that never leaves out a pixel lets the GPU skip whatever is hidden behind it. */
export type Paint = (stone: Carving | null, band: Band | null, level: Level, lion: boolean) => NodeMaterial;

/** One version of one carving on one side of the bridge: those all there, and those dissolving. */
interface Cast { which: number; side: number; band: Band; whole: InstancedMesh; melting: InstancedMesh; twins: InstancedMesh[] }

/** One kind of carving at every post, both sides, laid out again as the walker passes each bay. */
class Row {
  private casts: Cast[] = [];
  private shown = false;

  constructor(private carvings: Carving[], lion: boolean, paint: Paint, group: Group, above: Group) {
    const shared = new Map<string, NodeMaterial>();
    carvings.forEach((c, which) => LEVELS.forEach((level, i) => {
      const shape = c.shapes[level];
      if (!shape) return;
      // The last version there is goes on into the distance.
      const last = !LEVELS.slice(i + 1).some((l) => c.shapes[l]), band: Band = last ? [BANDS[level][0], BANDS[level][1], 900, 901] : BANDS[level];
      const close = level === 'near' || level === 'mid' ? c : null;
      const material = (b: Band | null) => {
        const key = `${level} ${b}`, m = (!close && shared.get(key)) || paint(close, b, level, lion);
        if (!close) shared.set(key, m);
        return m;
      };
      const all = material(null), some = material(band);
      // Mirrored for the left side, so the GPU knows which way every face looks and skips those turned away.
      for (const side of [1, -1]) {
        const make = (m: NodeMaterial) => {
          const mesh = new InstancedMesh(shape, m, 4 * REACH + 2);
          mesh.frustumCulled = false;
          mesh.scale.x = side;
          // Close stone first: what stands behind it is then never shaded.
          mesh.renderOrder = i * 2 - 2;
          group.add(mesh);
          return mesh;
        };
        const whole = make(all), melting = make(some);
        // The same stone again for the bridge overhead: it hangs in a group turned upside down, and stands in the same places.
        const twins = [whole, melting].map((one) => {
          const twin = new InstancedMesh(shape, one.material, 0);
          twin.instanceMatrix = one.instanceMatrix;
          twin.frustumCulled = false;
          twin.scale.x = side;
          twin.renderOrder = one.renderOrder + 1;
          above.add(twin);
          return twin;
        });
        this.casts.push({ which, side, band, whole, melting, twins });
      }
    }));
  }

  start(): void { for (const c of this.casts) c.whole.count = c.melting.count = 0; }

  /** `m` places it as if the bridge had only its right side. `from` and `to`: how near and how far any of it can be until the next layout. Two versions overlap where they dissolve. */
  put(which: number, side: number, from: number, to: number, m: Matrix4): void {
    for (const c of this.casts) {
      if (c.which !== which % this.carvings.length || c.side !== side || to <= c.band[0] || from >= c.band[3]) continue;
      const mesh = from >= c.band[1] && to <= c.band[2] ? c.whole : c.melting;
      mesh.setMatrixAt(mesh.count++, m);
    }
  }

  done(): void {
    for (const c of this.casts) for (const mesh of [c.whole, c.melting]) {
      // The first time everything is drawn, if only at no size, so that no shader is left to be built during the walk.
      if (!this.shown && !mesh.count) mesh.setMatrixAt(mesh.count++, NOWHERE);
      if (!(mesh.visible = mesh.count > 0)) continue;
      const m = mesh.instanceMatrix;
      m.clearUpdateRanges();
      m.addUpdateRange(0, mesh.count * 16);
      m.needsUpdate = true;
    }
    this.shown = true;
    for (const c of this.casts) c.twins.forEach((t, i) => { const one = i ? c.melting : c.whole; t.count = one.count; t.visible = one.visible; });
  }

  dispose(): void {
    for (const c of this.carvings) { for (const g of Object.values(c.shapes)) g.dispose(); c.light.dispose(); c.more?.dispose(); }
    for (const c of this.casts) { c.whole.dispose(); c.melting.dispose(); }
  }
}

/** Bays from the nearest out, so near stone hides far stone before it is shaded. */
const ORDER = Array.from({ length: 2 * REACH + 1 }, (_, i) => (i % 2 ? -1 : 1) * Math.ceil(i / 2));
/** How much wider than the picture bays are laid out, so that turning the head rarely needs a new layout. */
const SPARE = 1.25;

/** The endless balustrade: a post, a lion and a bay of railing every 2.38 m. */
export class Balustrade {
  readonly group = new Group();
  /** The other bridge's stone. */
  readonly above = new Group();
  private lions: Row;
  private rails: Row;
  private at = NaN;
  private from = 0;
  /** Which bays are laid out, two sides to each: those in sight, and some to spare. */
  private laid = new Uint8Array(ORDER.length * 2);
  /** Lions turn to whoever passes, but only while they are out of the picture. */
  heedful = false;
  /** How far round each lion stands that has turned, by bay and side. */
  private turns = new Map<number, number>();
  private frustum = new Frustum();
  private wide = new Matrix4();
  private box = new Box3();

  constructor(carvings: Carvings, paint: Paint) {
    this.lions = new Row(carvings.lions, true, paint, this.group, this.above);
    this.rails = new Row(carvings.rails, false, paint, this.group, this.above);
    this.above.scale.y = -1;

  }

  /** Whether any of a bay on one side is in the picture. Set `frustum` first. */
  private sees(b: number, side: number): boolean {
    const y = deckHeight((b + 0.5) * BAY);
    this.box.min.set(side * RAIL_X - 0.75, y - 0.7, (b + 0.5) * BAY - 0.6);
    this.box.max.set(side * RAIL_X + 0.75, y + 2.1, (b + 1.5) * BAY + 0.2);
    if (this.frustum.intersectsBox(this.box)) return true;
    if (!this.above.visible) return false;
    [this.box.min.y, this.box.max.y] = [this.above.position.y - this.box.max.y, this.above.position.y - this.box.min.y];
    return this.frustum.intersectsBox(this.box);
  }

  turned(b: number, side: number): number { return this.turns.get(b * 2 + (side > 0 ? 1 : 0)) ?? 0; }

  /** The world was moved under the walker, by whole bays. */
  shift(z: number): void { const by = Math.round(z / BAY) * 2; this.from += by / 2; this.at += by / 2; this.turns = new Map([...this.turns].map(([k, v]) => [k + by, v])); }

  follow(eye: Vector3, camera: PerspectiveCamera): void {
    const here = Math.floor(eye.z / BAY), look = (spare: number) => {
      const e = this.wide.copy(camera.projectionMatrix).elements;
      e[0] /= spare; e[5] /= spare;
      this.frustum.setFromProjectionMatrix(this.wide.multiply(camera.matrixWorldInverse), camera.coordinateSystem, camera.reversedDepth);
    };
    let due = here !== this.at;
    if (!due) {
      look(1);
      for (let i = 0; i < this.laid.length && !due; i++) due = !this.laid[i] && this.sees(here + ORDER[i >> 1], i & 1 ? 1 : -1);
    }
    if (!due) return;
    this.at = here;
    look(SPARE);
    this.lions.start(); this.rails.start();
    const m = new Matrix4(), before = this.laid.slice(), moved = here - this.from;
    this.from = here;
    for (let i = 0; i < this.laid.length; i++) {
      const b = here + ORDER[i >> 1], side = i & 1 ? 1 : -1;
      // Where this bay lay in the last layout, which was counted from another bay.
      const off = ORDER[i >> 1] + moved, was = Math.abs(off) <= REACH && before[(off < 0 ? -2 * off - 1 : 2 * off) * 2 + (i & 1)];
      if (!was && (this.heedful || this.turns.size)) this.turns.set(b * 2 + (i & 1), this.heedful ? toward(b, side, eye.x, eye.z) : 0);
      if (!(this.laid[i] = Number(this.sees(b, side)))) continue;
      const at = postAt(b);
      // The eye is anywhere in its bay; a bay of railing runs from its post to the next.
      const gap = (a: number, e: number) => [Math.max(0, a - (here + 1) * BAY, here * BAY - e), Math.max(e - here * BAY, (here + 1) * BAY - a)] as const;
      this.lions.put(lionOf(b, side), side, ...gap(at - 0.25, at + 0.25), standLion(b, side, m, this.turned(b, side)));
      this.rails.put(railOf(b, side), side, ...gap(at - 0.16, at + BAY), standRail(b, m));
    }
    this.lions.done(); this.rails.done();
  }

  dispose(): void { this.lions.dispose(); this.rails.dispose(); }
}
