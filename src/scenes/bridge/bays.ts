import type { Matrix4 } from 'three/webgpu';
import { BAY, RAIL_X, WRAP, deckHeight } from './layout';

/** What stands where along the bridge, and how. Everything that needs to know (stone, the deck's light, shade) asks here. `side` is 1 for +x, -1 for -x. */
const COUNT = Math.round(WRAP / BAY);
/** The same bay comes round again after this many. */
const turn = (b: number) => ((b % COUNT) + COUNT) % COUNT;

/** Where along the bridge the post of a bay stands. Its railing runs from there to the next post. */
export const postAt = (b: number) => (b + 0.5) * BAY;

/** Which carving, before it is cut down to how many there are. Uneven steps: neighbours and opposite posts always differ. */
export function lionOf(b: number, side: number): number { const n = turn(b); return n * 3 + Math.floor(n / 8) * 2 + (side > 0 ? 0 : 4 + (n % 3)); }
export function railOf(b: number, side: number): number { const n = turn(b); return n + (side > 0 ? 0 : 2) + Math.floor(n / 5); }

/** Places a post's lion as if the bridge had only its right side. */
export function standLion(b: number, side: number, m: Matrix4): Matrix4 {
  const at = postAt(b), y = deckHeight(at), h = Math.sin(turn(b) * 12.9898 + side * 4.1) * 43758.5453, r = h - Math.floor(h);
  const c = Math.cos((r - 0.5) * 0.09), s = Math.sin((r - 0.5) * 0.09), w = 0.98 + 0.04 * r, t = 0.97 + 0.06 * r;
  return m.set(c * w, 0, side * s, RAIL_X, 0, t, 0, y + 1.225 * (1 - t), -side * s * w, 0, c, at, 0, 0, 0, 1);
}

/** The railing climbs with the deck while its posts and uprights stay plumb, as the real one does. */
export function standRail(b: number, m: Matrix4): Matrix4 {
  const at = postAt(b), y = deckHeight(at);
  return m.set(1, 0, 0, RAIL_X, 0, 1, (deckHeight(at + BAY) - y) / BAY, y, 0, 0, 1, at, 0, 0, 0, 1);
}
