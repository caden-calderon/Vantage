import { Box3, type BufferGeometry, Frustum, Group, InstancedMesh, LinearMipmapLinearFilter, Matrix4, type Mesh, type NodeMaterial, type PerspectiveCamera, Texture, Vector3 } from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { BAY, RAIL_X, WRAP, deckHeight } from './layout';

/** Sculpted stone from tools/, with its light baked in: close and middle versions drawn with a texture, a distant one coloured by vertex. */
interface Carving { near: BufferGeometry; mid: BufferGeometry; far: BufferGeometry; light: Texture }
export interface Carvings { lions: Carving[]; rails: Carving[] }

const LIONS = ['ball', 'pinned', 'climber', 'roar', 'rider', 'calm', 'pair', 'gazer'];
const RAILS = ['rail_1', 'rail_2', 'rail_3', 'rail_4'];
/** Bays drawn either way. */
const REACH = 62;
/** Where each version dissolves in and out, in metres along the bridge from the eye: [in from, in by, out from, out by]. */
export type Band = [number, number, number, number];
const BANDS: Record<'near' | 'mid' | 'far', Band> = { near: [-2, -1, 6, 9], mid: [6, 9, 27, 36], far: [27, 36, 900, 901] };
type Level = keyof typeof BANDS;
const LEVELS = Object.keys(BANDS) as Level[];
const COUNT = Math.round(WRAP / BAY);

async function load(folder: string, name: string): Promise<Carving> {
  const base = `${import.meta.env.BASE_URL}${folder}/${name}`;
  const [gltf, between, image] = await Promise.all([
    new GLTFLoader().loadAsync(`${base}.glb`),
    new GLTFLoader().loadAsync(`${base}_mid.glb`),
    fetch(`${base}.png`).then((r) => { if (!r.ok) throw new Error(`${name}: ${r.status}`); return r.blob(); })
      .then((b) => createImageBitmap(b, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })),
  ]);
  const part = (end: string, from = gltf) => { const m = from.scene.getObjectByName(name + end) as Mesh; return m.geometry.clone().translate(m.position.x, 0, 0); };
  const light = new Texture(image);
  light.flipY = false;                    // the exporter already turned the coordinates
  light.generateMipmaps = true;
  light.minFilter = LinearMipmapLinearFilter;
  light.anisotropy = 8;
  light.needsUpdate = true;
  return { near: part('_near', between), mid: part('_mid', between), far: part('_far'), light };
}

export async function loadCarvings(): Promise<Carvings> {
  const [lions, rails] = await Promise.all([Promise.all(LIONS.map((n) => load('lions', n))), Promise.all(RAILS.map((n) => load('stone', n)))]);
  return { lions, rails };
}

export type Paint = (light: Texture | null, band: Band, level: Level) => NodeMaterial;

/** One kind of carving at every post, both sides, laid out again as the walker passes each bay. */
class Row {
  /** Two of each kind: as carved for one side, mirrored for the other, so the GPU knows which way every face looks and skips those turned away. */
  private sets: Record<Level, InstancedMesh>[];

  constructor(private carvings: Carving[], paint: Paint, group: Group) {
    const far = paint(null, BANDS.far, 'far');
    this.sets = carvings.flatMap((c) => {
      const near = paint(c.light, BANDS.near, 'near'), mid = paint(c.light, BANDS.mid, 'mid');
      return [1, -1].map((side) => {
        const make = (level: Level, m: NodeMaterial) => {
          const mesh = new InstancedMesh(c[level], m, 4 * REACH + 2);
          mesh.frustumCulled = false;
          mesh.scale.x = side;
          // Close stone first: what stands behind it is then never shaded.
          mesh.renderOrder = LEVELS.indexOf(level) * 2 - 2;
          group.add(mesh);
          return mesh;
        };
        return { near: make('near', near), mid: make('mid', mid), far: make('far', far) };
      });
    });
  }

  start(): void { for (const s of this.sets) for (const l of LEVELS) s[l].count = 0; }

  /** `m` places it as if the bridge had only its right side. `from` and `to`: how near and how far any of it can be until the next layout. Two versions overlap where they dissolve. */
  put(which: number, side: number, from: number, to: number, m: Matrix4): void {
    const s = this.sets[(which % this.carvings.length) * 2 + (side > 0 ? 0 : 1)];
    for (const l of LEVELS) if (to > BANDS[l][0] && from < BANDS[l][3]) s[l].setMatrixAt(s[l].count++, m);
  }

  done(): void {
    for (const s of this.sets) for (const l of LEVELS) {
      const mesh = s[l], m = mesh.instanceMatrix;
      if (!(mesh.visible = mesh.count > 0)) continue;
      m.clearUpdateRanges();
      m.addUpdateRange(0, mesh.count * 16);
      m.needsUpdate = true;
    }
  }

  dispose(): void {
    for (const c of this.carvings) { for (const l of LEVELS) c[l].dispose(); c.light.dispose(); }
    for (const s of this.sets) for (const l of LEVELS) s[l].dispose();
  }
}

/** Bays from the nearest out, so near stone hides far stone before it is shaded. */
const ORDER = Array.from({ length: 2 * REACH + 1 }, (_, i) => (i % 2 ? -1 : 1) * Math.ceil(i / 2));
/** How much wider than the picture bays are laid out, so that turning the head rarely needs a new layout. */
const SPARE = 1.25;

/** The endless balustrade: a post, a lion and a bay of railing every 2.38 m. */
export class Balustrade {
  readonly group = new Group();
  private lions: Row;
  private rails: Row;
  private at = NaN;
  /** Which bays are laid out, two sides to each: those in sight, and some to spare. */
  private laid = new Uint8Array(ORDER.length * 2);
  private frustum = new Frustum();
  private wide = new Matrix4();
  private box = new Box3();

  constructor(carvings: Carvings, paint: Paint) {
    this.lions = new Row(carvings.lions, paint, this.group);
    this.rails = new Row(carvings.rails, paint, this.group);
  }

  /** Whether any of a bay on one side is in the picture. Set `frustum` first. */
  private sees(b: number, side: number): boolean {
    const y = deckHeight((b + 0.5) * BAY);
    this.box.min.set(side * RAIL_X - 0.75, y - 0.7, (b + 0.5) * BAY - 0.6);
    this.box.max.set(side * RAIL_X + 0.75, y + 2.1, (b + 1.5) * BAY + 0.2);
    return this.frustum.intersectsBox(this.box);
  }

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
    const m = new Matrix4();
    for (let i = 0; i < this.laid.length; i++) {
      const b = here + ORDER[i >> 1], side = i & 1 ? 1 : -1;
      if (!(this.laid[i] = Number(this.sees(b, side)))) continue;
      const at = (b + 0.5) * BAY, n = ((b % COUNT) + COUNT) % COUNT, y = deckHeight(at);
      // The eye is anywhere in its bay; a bay of railing runs from its post to the next.
      const gap = (a: number, e: number) => [Math.max(0, a - (here + 1) * BAY, here * BAY - e), Math.max(e - here * BAY, (here + 1) * BAY - a)] as const;
      const h = Math.sin(n * 12.9898 + side * 4.1) * 43758.5453, r = h - Math.floor(h);
      const c = Math.cos((r - 0.5) * 0.09), s = Math.sin((r - 0.5) * 0.09), w = 0.98 + 0.04 * r, t = 0.97 + 0.06 * r;
      // Uneven steps through eight carvings: neighbours and opposite posts always differ.
      m.set(c * w, 0, side * s, RAIL_X, 0, t, 0, y + 1.225 * (1 - t), -side * s * w, 0, c, at, 0, 0, 0, 1);
      this.lions.put(n * 3 + Math.floor(n / 8) * 2 + (side > 0 ? 0 : 4 + (n % 3)), side, ...gap(at - 0.25, at + 0.25), m);
      // The railing climbs with the deck while its posts and uprights stay plumb, as the real one does.
      m.set(1, 0, 0, RAIL_X, 0, 1, (deckHeight(at + BAY) - y) / BAY, y, 0, 0, 1, at, 0, 0, 0, 1);
      this.rails.put(n + (side > 0 ? 0 : 2) + Math.floor(n / 5), side, ...gap(at - 0.16, at + BAY), m);
    }
    this.lions.done(); this.rails.done();
  }

  dispose(): void { this.lions.dispose(); this.rails.dispose(); }
}
