import type { Matrix4 } from 'three/webgpu';
import { seeded } from '../../core/random';
import { BAY, RAIL_X, WRAP, deckHeight } from './layout';

/** What stands where along the bridge, and how. Everything that needs to know (stone, the deck's light, shade) asks here. `side` is 1 for +x, -1 for -x. */
const COUNT = Math.round(WRAP / BAY);
/** The same bay comes round again after this many. */
const round = (b: number) => ((b % COUNT) + COUNT) % COUNT;

/** Where along the bridge the post of a bay stands. Its railing runs from there to the next post. */
export const postAt = (b: number) => (b + 0.5) * BAY;

/** How many bays of railing there are to choose from, and which one stands where: never the same as either of the two before it, or as the one across. */
export const RAIL_KINDS = 6;
/** Bays whose snow leans toward the deck, counted from 0: `CAPS` in tools/stone/rail.py. */
const DECKWARD = [0, 1, 4];
const RAIL_ORDER = (() => {
  const rand = seeded(17), rows = [new Uint8Array(COUNT), new Uint8Array(COUNT)];
  for (let n = 0; n < COUNT; n++) rows.forEach((row, s) => {
    // The last ones also have to suit the first.
    const taken = [1, 2].flatMap((k) => [row[round(n - k)], ...(n + k >= COUNT ? [row[round(n + k)]] : [])]).concat(s ? rows[0][n] : []);
    // The wind blows from +x: where the snow leans the way it should on this side, a bay is three times as likely.
    const free = Array.from({ length: RAIL_KINDS }, (_, i) => i).filter((i) => !taken.includes(i)).flatMap((i) => (DECKWARD.includes(i) === (s === 0) ? [i, i, i] : [i]));
    row[n] = free[Math.floor(rand() * free.length)] ?? (row[round(n - 1)] + 1) % RAIL_KINDS;
  });
  return rows;
})();
export function railOf(b: number, side: number): number { return RAIL_ORDER[side > 0 ? 0 : 1][round(b)]; }

/** Which lion, before it is cut down to how many there are. Uneven steps: neighbours and opposite posts always differ. */
export function lionOf(b: number, side: number): number { const n = round(b); return n * 3 + Math.floor(n / 8) * 2 + (side > 0 ? 0 : 4 + (n % 3)); }

/** Places a post's lion as if the bridge had only its right side. `turn`: how far round it has been turned, radians. */
export function standLion(b: number, side: number, m: Matrix4, turn = 0): Matrix4 {
  const at = postAt(b), y = deckHeight(at), h = Math.sin(round(b) * 12.9898 + side * 4.1) * 43758.5453, r = h - Math.floor(h);
  const a = side * (r - 0.5) * 0.09 + turn, c = Math.cos(a), s = Math.sin(a), w = 0.98 + 0.04 * r, t = 0.97 + 0.06 * r;
  return m.set(c * w, 0, s, RAIL_X, 0, t, 0, y + 1.225 * (1 - t), -s * w, 0, c, at, 0, 0, 0, 1);
}

/** How far a lion must turn to look at a place. Not all the way: they are stone. */
export function toward(b: number, side: number, x: number, z: number): number {
  return Math.max(-0.95, Math.min(0.95, Math.atan2(z - postAt(b), RAIL_X - side * x)));
}

/** The railing climbs with the deck while its posts and uprights stay plumb, as the real one does. */
export function standRail(b: number, m: Matrix4): Matrix4 {
  const at = postAt(b), y = deckHeight(at);
  return m.set(1, 0, 0, RAIL_X, 0, 1, (deckHeight(at + BAY) - y) / BAY, y, 0, 0, 1, at, 0, 0, 0, 1);
}
