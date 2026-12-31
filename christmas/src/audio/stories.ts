import { type House, Rooms, type Spot, indoors } from './open';
import type { Kind, Show, Source } from './place';

/** A house: where the middle of its front stands, and which way that looks, counted as yaw is. */
export interface Lot { name: string; x: number; y: number; z: number; yaw: number }

/**
 * What each house is heard to be in the middle of (docs/STORIES.md), over what its rooms say of themselves. `not` silences a kind there: her television is turned down so that she would hear the
 * telephone; nobody reads aloud against one; a game that is paused says nothing. `on` is what their television shows (tools/houses/homes.py): a programme, or something that is no programme at all.
 * Places in the house's own axes, over the snow, each some way behind the window one looks in at. A house one can walk into tells its own (open.ts); what stands here of it holds while it is shut.
 */
const STORIES: Record<string, { not?: Kind[]; has?: Spot[]; on?: Show | Kind }> = {
  show: { on: 'weather' }, couple: { on: 'fire' }, icicles: { on: 'static' }, kids: { on: 'comedy' }, den: { not: ['tv'] },
  party: { not: ['music', 'tv'], has: [['disc', 3.6, 2.8, 1.2]] },
  blue: { not: ['tv', 'music'], has: [['runout', -1.7, 2.2, 1.2]] },
  engineer: { not: ['tv', 'music'], has: [['railway', 4.7, 2.6, 1.2]] },
  grandmother: { not: ['tv', 'clock'], has: [['mantel', 1.4, 2.6, 1.9]] },
  candles: { not: ['tv', 'clock', 'music'], has: [['fire', -5.9, 4, 1]] },
};

/** What stands out of doors by itself, as plan/plan.json calls it, and how it sounds, so high up; `free` of the mains. What its builder says it does (it hums, it creaks) is not listened to then. */
const ALONE: Record<string, { kind: Kind; up: number; free?: boolean }> = { train: { kind: 'train', up: 0.2 }, payphone: { kind: 'payphone', up: 1.9 }, swings: { kind: 'creak', up: 2.3, free: true }, paper_light: { kind: 'bags', up: 0.2, free: true }, paper_light_b: { kind: 'bags', up: 0.2, free: true }, paper_light_out: { kind: 'bags', up: 0.2, free: true }, little_spruce: { kind: 'spruce', up: 1.3, free: true } };
export interface Thing { asset: string; x: number; y: number; z: number }

const SHOWS = new Set<string>(['comedy', 'film', 'weather']);

/** Into the world from a house's own axes. */
const there = (l: Lot, right: number, back: number): [number, number] => [l.x + right * Math.cos(l.yaw) - back * Math.sin(l.yaw), l.z - right * Math.sin(l.yaw) - back * Math.cos(l.yaw)];
/** And from the world, `dx` and `dz` off the middle of its front. */
export const into = (l: Lot, dx: number, dz: number): [right: number, back: number] => [dx * Math.cos(l.yaw) - dz * Math.sin(l.yaw), -dx * Math.sin(l.yaw) - dz * Math.cos(l.yaw)];

/** Everything that sounds, once every house has had its say; and of that, what stands in a house one can walk into, and in which. `houses`: those one can walk into, by name (floors.ts). A house's circuit is its number among the lots, from 1. */
export function told(sources: Source[], lots: Lot[], houses: Map<string, House>, things: Thing[] = []): { sources: Source[]; home: Map<Source, Lot> } {
  const all: Source[] = [], home = new Map<Source, Lot>(), put = (l: Lot, [kind, right, back, up, more]: Spot): Source => { const [x, z] = there(l, right, back); return { kind, x, y: l.y + up, z, circuit: lots.indexOf(l) + 1, more }; };
  const rooms = new Map(lots.flatMap((l) => { const h = houses.get(l.name); return h ? [[l, new Rooms(h)] as const] : []; }));
  const alone = things.filter((t) => t.asset in ALONE);
  for (const { asset, x, y, z } of alone) { const { kind, up, free } = ALONE[asset]; all.push({ kind, x, y: y + up, z, circuit: free ? 0 : lots.length + 1 }); }
  for (const said of sources) {
    if (alone.some((t) => Math.hypot(t.x - said.x, t.z - said.z) < 1)) continue;
    // Only a swing goes on by itself. A door, a step or a shutter waits for the wind.
    const s: Source = said.kind === 'creak' && alone.length ? { ...said, kind: 'hinge' } : said, lot = lots[s.circuit - 1], within = lot && rooms.get(lot);
    if (!lot) { all.push(s); continue; }
    const [right, back] = into(lot, s.x - lot.x, s.z - lot.z);
    if (within) {
      const { house } = within;
      if (house.not?.some(([kind, r, b]) => kind === s.kind && (r === undefined || Math.hypot(right - r, back - b!) < 0.6))) continue;
      // A chair that creaks is not a swing; the house does its own creaking.
      const show = s.kind === 'tv' ? STORIES[lot.name]?.on : undefined;
      if (!indoors(house, right, back)) all.push(s.kind === 'fire' && back > house.extent[3] ? { ...s, kind: 'campfire' } : s); else if (show) home.set(SHOWS.has(show) ? { ...s, show: show as Show } : { ...s, kind: show as Kind, wired: true }, lot); else if (s.kind !== 'creak' && s.kind !== 'hinge') home.set({ ...s, kind: house.rooms[within.at(right, back, s.y - lot.y - house.floor)].called?.[s.kind] ?? house.called[s.kind] ?? s.kind, more: undefined }, lot);
      continue;
    }
    if (STORIES[lot.name]?.not?.includes(s.kind)) continue;
    const on = s.kind === 'tv' ? STORIES[lot.name]?.on : undefined;
    // What hums behind a wall is a refrigerator, not a street lamp; and logs that burn on a television go out with it.
    if (on) all.push(SHOWS.has(on) ? { ...s, show: on as Show } : { ...s, kind: on as Kind, wired: true }); else all.push(s.kind === 'hum' && back > 0.3 ? { ...s, kind: 'fridge' } : s);
  }
  // Where its builders have said it themselves, they know better where it stands.
  for (const l of lots) if (!rooms.has(l)) for (const spot of STORIES[l.name]?.has ?? []) { const s = put(l, spot); if (!all.some((x) => x.kind === s.kind && x.circuit === s.circuit)) all.push(s); }
  for (const [l, { house }] of rooms) {
    const named = new Set([...home].flatMap(([s, at]) => (at === l ? [s.kind] : [])));
    for (const [kind, right, back, up, more] of house.has) if (!named.has(kind)) home.set(put(l, [kind, right, back, up + house.floor, more]), l);
  }
  return { sources: [...all, ...home.keys()], home };
}
