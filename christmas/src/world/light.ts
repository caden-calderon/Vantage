import { Data3DTexture, DataTexture, HalfFloatType, LinearFilter, RGBAFormat, RepeatWrapping, ClampToEdgeWrapping, RedFormat, UnsignedByteType } from 'three/webgpu';
import { sampler, texture, texture3D } from 'three/tsl';
import { shader } from '../core/shader';
import type { World } from './data';
import { D, W } from './layout';
import type { Power } from './power';

/** The air's cells: where the lowest begins, how tall one is and how many stand on each other. tools/light/air.py */
const FLOOR = -1.2, TALL = 0.6, STOREYS = 32;

/** Light passing through a place from all round, by everything that burns there now. Before exposure, before what the snow does with it. */
export const airAt = shader<'vec3'>(`
fn airAt(p: vec3f, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler) -> vec3f {
  let at = p.xz * ${`vec2f(${(1 / W).toFixed(8)}, ${(1 / D).toFixed(8)})`} + 0.5;
  let up = (p.y - ${FLOOR.toFixed(2)}) * ${(1 / (TALL * STOREYS)).toFixed(6)};
  let a = textureSampleLevel(air3, smooth_, vec3f(at, clamp(up, 0.5 / ${STOREYS}.0, 1.0 - 0.5 / ${STOREYS}.0)), 0.0);
  let m = textureSampleLevel(mains, smooth_, at, 0.0);
  // Above the last cell it thins out with height.
  return (a.rgb * m.rgb + sodium * (a.a * m.a)) * exp(-0.12 * max(0.0, p.y - ${(FLOOR + TALL * STOREYS).toFixed(2)}));
}`);

/** The night sky itself, toward v: deep blue, a touch paler and warmer low down where a town must be. */
export const heaven = shader<'vec3'>(`
fn heaven(v: vec3f, night: vec3f) -> vec3f {
  let low = exp(-3.5 * max(v.y, 0.0));
  let town = pow(max(0.0, dot(normalize(v.xz + vec2f(1e-5)), vec2f(0.8, -0.6))), 2.0) * exp(-6.0 * max(v.y, 0.0));
  return night * 0.3183 * (0.5 + 0.42 * low) + vec3f(1.0, 0.42, 0.2) * 0.00007 * town;
}`);

export function createLight(world: World, power: Power) {
  const { crate } = world, [storeys, deep, wide] = crate.shape('air');
  if (storeys !== STOREYS || deep !== D || wide !== W) throw new Error('The air has another shape than the page was written for');
  const air = new Data3DTexture(crate.get<Uint16Array>('air').slice() as never, W, D, STOREYS);
  air.format = RGBAFormat; air.type = HalfFloatType;
  air.minFilter = air.magFilter = LinearFilter;
  air.wrapS = air.wrapT = RepeatWrapping; air.wrapR = ClampToEdgeWrapping;
  air.unpackAlignment = 1; air.needsUpdate = true;
  // Height of the lowest roof over each spot, 0 where there is none.
  const has = crate.has('cover'), [rows, cols] = has ? crate.shape('cover') : [2, 2], cover = new DataTexture(has ? crate.get<Uint16Array>('cover').slice() as never : new Uint16Array(4), cols, rows, RedFormat, HalfFloatType);
  cover.wrapS = cover.wrapT = RepeatWrapping; cover.needsUpdate = true;
  const air3 = texture3D(air), mains = texture(power.mains), covers = texture(cover);
  return {
    /** Inputs of airAt but for the place. */
    place: { air3, mains, smooth_: sampler(air3 as never), sodium: power.sodium }, cover: covers,
    dispose: () => { air.dispose(); cover.dispose(); },
  };
}
export type Light = ReturnType<typeof createLight>;
void UnsignedByteType;
