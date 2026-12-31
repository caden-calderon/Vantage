import type { World as Built } from '../world/data';
import type { World } from './neighborhood';
import type { Source } from './place';

/** What tools/pack.py calls a fire among the lamps, how many numbers it gives to each, and how bright one is that burns as it should. */
const FIRE = 4, EACH = 9, BURNS = 0.2;

/** The world as built, for its sound: what its builders say sounds, every fire there is, where each house stands and which of them are open, and what stands about. */
export function heard({ head, crate }: Pick<Built, 'head' | 'crate'>): World {
  const lamps = crate.get<Float32Array>('lamp'), fires: Source[] = [];
  for (let i = 0; i < lamps.length; i += EACH) {
    const [x, y, z, r, g, b, circuit, , kind] = lamps.subarray(i, i + EACH);
    // Where only embers are left it is as much softer.
    if (kind === FIRE) fires.push({ kind: 'fire', x, y, z, circuit, more: Math.max(-9, Math.min(1.5, 10 * Math.log10((0.2126 * r + 0.7152 * g + 0.0722 * b) / BURNS))) });
  }
  return { tile: head.tile, sources: [...head.sounds, ...fires], lots: head.lots, open: head.insides?.map(([, lot]) => head.lots[lot].name), things: head.things, floors: head.floors };
}
