import { type BufferGeometry, DynamicDrawUsage, Group, InstancedMesh, LinearMipmapLinearFilter, Matrix4, type Mesh, type NodeMaterial, Texture } from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { BAY, RAIL_X, WRAP, deckHeight } from './layout';

/** Sculpted stone from tools/, with its light baked in: a close version drawn with a texture, a distant one coloured by vertex. */
interface Carving { near: BufferGeometry; far: BufferGeometry; light: Texture }
export interface Carvings { lions: Carving[]; rails: Carving[] }

const LIONS = ['ball', 'pinned', 'climber', 'roar', 'rider', 'calm', 'pair', 'gazer'];
const RAILS = ['rail_1', 'rail_2', 'rail_3', 'rail_4'];
/** Bays drawn either way, and how many of those are the close version. */
const REACH = 62, CLOSE = 5;
const COUNT = Math.round(WRAP / BAY);

async function load(folder: string, name: string): Promise<Carving> {
  const base = `${import.meta.env.BASE_URL}${folder}/${name}`;
  const [gltf, image] = await Promise.all([
    new GLTFLoader().loadAsync(`${base}.glb`),
    fetch(`${base}.png`).then((r) => { if (!r.ok) throw new Error(`${name}: ${r.status}`); return r.blob(); })
      .then((b) => createImageBitmap(b, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })),
  ]);
  const part = (end: string) => { const m = gltf.scene.getObjectByName(name + end) as Mesh; return m.geometry.clone().translate(m.position.x, 0, 0); };
  const light = new Texture(image);
  light.flipY = false;                    // the exporter already turned the coordinates
  light.generateMipmaps = true;
  light.minFilter = LinearMipmapLinearFilter;
  light.anisotropy = 8;
  light.needsUpdate = true;
  return { near: part('_near'), far: part('_far'), light };
}

export async function loadCarvings(): Promise<Carvings> {
  const [lions, rails] = await Promise.all([Promise.all(LIONS.map((n) => load('lions', n))), Promise.all(RAILS.map((n) => load('stone', n)))]);
  return { lions, rails };
}

export type Paint = (light: Texture | null) => NodeMaterial;

/** One kind of carving at every post, both sides, laid out again as the walker passes each bay. */
class Row {
  readonly sets: { near: InstancedMesh; far: InstancedMesh }[];

  constructor(private carvings: Carving[], paint: Paint, far: NodeMaterial, group: Group) {
    this.sets = carvings.map((c) => {
      const make = (g: BufferGeometry, m: NodeMaterial, max: number) => {
        const mesh = new InstancedMesh(g, m, max);
        mesh.instanceMatrix.setUsage(DynamicDrawUsage);
        mesh.frustumCulled = false;
        group.add(mesh);
        return mesh;
      };
      return { near: make(c.near, paint(c.light), 4 * CLOSE + 2), far: make(c.far, far, 4 * REACH + 2) };
    });
  }

  start(): void { for (const s of this.sets) s.near.count = s.far.count = 0; }
  put(which: number, near: boolean, m: Matrix4): void { const s = this.sets[which % this.sets.length], mesh = near ? s.near : s.far; mesh.setMatrixAt(mesh.count++, m); }
  done(): void { for (const s of this.sets) s.near.instanceMatrix.needsUpdate = s.far.instanceMatrix.needsUpdate = true; }

  dispose(): void {
    for (const c of this.carvings) { c.near.dispose(); c.far.dispose(); c.light.dispose(); }
    for (const s of this.sets) { s.near.dispose(); s.far.dispose(); }
  }
}

/** The endless balustrade: a post, a lion and a bay of railing every 2.38 m. */
export class Balustrade {
  readonly group = new Group();
  private lions: Row;
  private rails: Row;
  private at = NaN;

  constructor(carvings: Carvings, paint: Paint) {
    const far = paint(null);
    this.lions = new Row(carvings.lions, paint, far, this.group);
    this.rails = new Row(carvings.rails, paint, far, this.group);
  }

  follow(z: number): void {
    const here = Math.round(z / BAY - 0.5);
    if (here === this.at) return;
    this.at = here;
    this.lions.start(); this.rails.start();
    const m = new Matrix4();
    for (let b = here - REACH; b <= here + REACH; b++) for (const side of [-1, 1]) {
      const at = (b + 0.5) * BAY, n = ((b % COUNT) + COUNT) % COUNT, y = deckHeight(at), near = Math.abs(b - here) <= CLOSE;
      const h = Math.sin(n * 12.9898 + side * 4.1) * 43758.5453, r = h - Math.floor(h);
      const c = Math.cos((r - 0.5) * 0.09), s = Math.sin((r - 0.5) * 0.09), w = side * (0.98 + 0.04 * r), t = 0.97 + 0.06 * r;
      // Uneven steps through eight carvings: neighbours and opposite posts always differ.
      m.set(c * w, 0, s, side * RAIL_X, 0, t, 0, y + 1.225 * (1 - t), -s * w, 0, c, at, 0, 0, 0, 1);
      this.lions.put(n * 3 + Math.floor(n / 8) * 2 + (side > 0 ? 0 : 4 + (n % 3)), near, m);
      // The railing climbs with the deck while its posts and uprights stay plumb, as the real one does.
      m.set(side, 0, 0, side * RAIL_X, 0, 1, (deckHeight(at + BAY) - y) / BAY, y, 0, 0, 1, at, 0, 0, 0, 1);
      this.rails.put(n + (side > 0 ? 0 : 2) + Math.floor(n / 5), near, m);
    }
    this.lions.done(); this.rails.done();
  }

  dispose(): void { this.lions.dispose(); this.rails.dispose(); }
}
