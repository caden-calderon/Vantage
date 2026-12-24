import { ExternalTexture, LinearMipmapLinearFilter, RepeatWrapping, type Texture } from 'three/webgpu';
import { Squeezer } from '../core/squeeze';
import type { Source } from '../audio/place';
import { type Crate, openCrate } from './crate';

export interface Lot { name: string; type: string; x: number; y: number; z: number; yaw: number; drive: number; wide: number }
export interface Solid { poly?: [number, number][]; at?: [number, number]; r?: number; top: number }
export type { Source } from '../audio/place';
/** A floor one can stand on, y metres up. */
export interface Floor { poly: [number, number][]; y: number; kind: 'snow' | 'carpet' | 'wood' | 'lino' | 'tile' | 'concrete'; circuit: number }
export interface Part { lo: number[]; hi: number[]; tile: number[]; triangles: number }
export interface Baked { near: { a: number[]; b: number[] }; far: { a: number[]; b: number[] } }
export interface Head {
  tile: [number, number]; lots: Lot[]; pond: { x: number; z: number; a: number; b: number; y: number }; road: { half: number; line: [number, number][] }; trails: [number, number][][]; kinds: string[]; most: number[]; solids: Solid[]; floors?: Floor[]; insides?: [name: string, lot: number][]; sounds: Source[]; steam?: [x: number, y: number, z: number, size: number][];
  things: { asset: string; x: number; y: number; z: number; yaw: number }[]; yards: number[]; moving: string[]; palette: [number, number, number][]; glow: number;
  bulbs: { kinds: string[]; size: [number, number][]; strength: number[][][] };
}
/** A house, a yard or a tree: its shapes by level of detail, and for houses the light on them. */
export interface Model { crate: Crate; parts: Record<string, Part>; origin: [number, number, number]; swap: number; light: Partial<Record<'near' | 'far', { a: Texture; b: Texture; most: { a: number[]; b: number[] } }>> }
export interface World { head: Head; crate: Crate; houses: Model[]; insides: { model: Model; lot: number }[]; yards: Map<number, Model>; moving: Map<string, Model>; trees: Model[]; ground: { a: Texture; b: Texture }; stuff: { colour: Texture; relief: Texture } }

const base = `${import.meta.env.BASE_URL}world/`;
const picture = (file: string) => fetch(base + file).then((r) => { if (!r.ok || !/image/.test(r.headers.get('content-type') ?? '')) throw new Error(`${file}: ${r.status}`); return r.blob(); })
  .then((b) => createImageBitmap(b, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }));

/** `device` may still be on its way: the files are fetched meanwhile. */
export async function loadWorld(device: Promise<GPUDevice>): Promise<World> {
  const squeezer = device.then((d) => new Squeezer(d));
  const pack = async (images: Promise<ImageBitmap>[], kind: 'halve' | 'light', sharp: number, repeat: boolean): Promise<Texture> => {
    const [press, ...all] = await Promise.all([squeezer, ...images]), small = press.squeeze(all, kind), t = new ExternalTexture(small);
    for (const i of all) i.close();
    t.addEventListener('dispose', () => small.destroy());
    t.minFilter = LinearMipmapLinearFilter; t.anisotropy = sharp;
    if (repeat) t.wrapS = t.wrapT = RepeatWrapping;
    (t as { isArrayTexture: boolean }).isArrayTexture = all.length > 1;
    return t;
  };
  const crate = await openCrate(`${base}world.crate`), head = crate.head as unknown as Head;
  const model = async (name: string, lit = false): Promise<Model> => {
    const c = await openCrate(`${base}${name}.crate`), h = c.head as unknown as { parts: Record<string, Part>; origin?: [number, number, number]; swap?: number; baked: Baked | null }, light: Model['light'] = {};
    if (lit && h.baked) await Promise.all((['near', 'far'] as const).map(async (part) => {
      const [a, b] = await Promise.all([pack([picture(`${name}_${part}_a.avif`)], 'light', 4, false), pack([picture(`${name}_${part}_b.avif`)], 'light', 2, false)]);
      light[part] = { a, b, most: h.baked![part] };
    }));
    return { crate: c, parts: h.parts, origin: h.origin ?? [0, 0, 0], swap: h.swap ?? 34, light };
  };
  const layers = head.palette.map((_, i) => String(i).padStart(2, '0'));
  const insides = head.insides ?? [];
  const [houses, rooms, yards, trees, moving, a, b, colour, relief] = await Promise.all([
    Promise.all(head.lots.map((l) => model(l.name, true))), Promise.all(insides.map(([name]) => model(name, true))), Promise.all(head.yards.map((i) => model(`yard_${i}`))), Promise.all(head.kinds.map((k) => model(k))), Promise.all(head.moving.map((k) => model(k))),
    pack([picture('ground_a.avif')], 'light', 8, true), pack([picture('ground_b.avif')], 'light', 8, true),
    pack(layers.map((i) => picture(`tex/${i}_c.avif`)), 'halve', 8, true), pack(layers.map((i) => picture(`tex/${i}_n.avif`)), 'halve', 4, true),
  ]);
  return { head, crate, houses, insides: insides.map(([, lot], i) => ({ model: rooms[i], lot })), yards: new Map(head.yards.map((n, i) => [n, yards[i]])), moving: new Map(head.moving.map((n, i) => [n, moving[i]])), trees, ground: { a, b }, stuff: { colour, relief } };
}
