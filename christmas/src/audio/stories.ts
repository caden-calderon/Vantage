import type { Kind, Show, Source } from './place';

/** A house: where the middle of its front stands, and which way that looks, counted as yaw is. */
export interface Lot { name: string; x: number; y: number; z: number; yaw: number }

type Spot = readonly [kind: Kind, right: number, back: number, up: number];
/**
 * What each house is heard to be in the middle of (docs/STORIES.md), over what its rooms say of themselves. `not` silences a kind there: her television is turned down so that she would hear the
 * telephone; nobody reads aloud against one; a game that is paused says nothing. `on` is what their television shows (tools/houses/homes.py): a programme, or something that is no programme at all.
 * Places in the house's own axes, each some way behind the window one looks in at.
 */
const STORIES: Record<string, { not?: Kind[]; has?: Spot[]; on?: Show | Kind }> = {
  show: { on: 'weather' }, couple: { on: 'fire' }, icicles: { on: 'static' }, kids: { on: 'comedy' }, den: { not: ['tv'] },
  party: { not: ['music', 'tv'], has: [['party', 3.6, 2.8, 1.2]] },
  blue: { not: ['tv', 'music'], has: [['runout', -1.7, 2.2, 1.2]] },
  engineer: { not: ['tv', 'music'], has: [['railway', 4.7, 2.6, 1.2]] },
  grandmother: { not: ['tv', 'clock'], has: [['mantel', 1.4, 2.6, 1.9]] },
  candles: { not: ['tv', 'clock', 'music'], has: [['fire', -3.6, 3, 1]] },
};

/** The house one can walk into, and where in it things stand unless its own list (out/kit/ladder_in.json) knows better. */
export const OPEN = 'ladder';
const AT_HOME: Spot[] = [['feed', -3.87, 2.75, 1.13], ['clock', -0.42, 4.2, 2], ['fridge', 3.3, 6.9, 1.2], ['duct', -2.2, 6.7, 1.2], ['monitor', 0.6, 7.1, 1.35], ['strings', -3.7, 0.95, 1.5], ['draft', 0, 0.1, 0.55]];
/** The kinds a room may call them by. Its television is plugged into the camcorder, so what comes out of it is whoever holds that. */
const CALLED: Partial<Record<Kind, Kind>> = { hum: 'fridge', furnace: 'duct', tv: 'feed' };
const SHOWS = new Set<string>(['comedy', 'film', 'weather']);

/** Into the world from a house's own axes. */
const there = (l: Lot, right: number, back: number): [number, number] => [l.x + right * Math.cos(l.yaw) - back * Math.sin(l.yaw), l.z - right * Math.sin(l.yaw) - back * Math.cos(l.yaw)];
/** And from the world, `dx` and `dz` off the middle of its front. */
export const into = (l: Lot, dx: number, dz: number): [right: number, back: number] => [dx * Math.cos(l.yaw) - dz * Math.sin(l.yaw), -dx * Math.sin(l.yaw) - dz * Math.cos(l.yaw)];

/** Everything that sounds, once every house has had its say. A house's circuit is its number among the lots, from 1. */
export function told(sources: Source[], lots: Lot[]): { sources: Source[]; home: Set<Source> } {
  const all: Source[] = [], home = new Set<Source>(), put = (l: Lot, circuit: number, [kind, right, back, up]: Spot): Source => { const [x, z] = there(l, right, back); return { kind, x, y: l.y + up, z, circuit }; };
  const open = lots.findIndex((l) => l.name === OPEN);
  for (const s of sources) {
    const lot = lots[s.circuit - 1];
    if (lot && STORIES[lot.name]?.not?.includes(s.kind)) continue;
    if (!lot) { all.push(s); continue; }
    const [right, back] = into(lot, s.x - lot.x, s.z - lot.z);
    if (s.circuit - 1 !== open) {
      const on = s.kind === 'tv' ? STORIES[lot.name]?.on : undefined;
      // What hums behind a wall is a refrigerator, not a street lamp.
      if (on) all.push(SHOWS.has(on) ? { ...s, show: on as Show } : { ...s, kind: on as Kind }); else all.push(s.kind === 'hum' && back > 0.3 ? { ...s, kind: 'fridge' } : s);
      continue;
    }
    const indoors = right > -9 && right < 3.9 && back > 0 && back < 7.6;
    // A chair that creaks is not a swing; the house does its own creaking.
    if (!indoors) all.push(s); else if (s.kind !== 'creak') home.add({ ...s, kind: CALLED[s.kind] ?? s.kind });
  }
  lots.forEach((l, i) => STORIES[l.name]?.has?.forEach((spot) => all.push(put(l, i + 1, spot))));
  if (open >= 0) for (const spot of AT_HOME) if (![...home].some((s) => s.kind === spot[0])) home.add(put(lots[open], open + 1, spot));
  return { sources: [...all, ...home], home };
}
