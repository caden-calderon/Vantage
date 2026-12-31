// What a new house needs here: nothing. Its rooms, doorways, stairs, creaking boards and the way in are read off its floors (floors.ts) once the page can walk into it, and what its builder says sounds (a.sound) stands where it was put.
// If something there is called otherwise (a stove for a furnace), or is there or silent without the builder saying so, or the rooms are bare: one entry in LIKE, below; that is all of it.
// Its floors must be: one piece in the front doorway (0 to 0.18 back), one in every inner doorway as thin as the wall, one for each tread; to write all of it down by hand instead, put it into HOUSES.
import type { Kind } from './place';
import { clamp, smooth } from './shelf';
import type { Surface } from './steps';

/** Left, front, right and back edge, metres in a house's own axes: right along its front from the middle, back into it. */
export type Box = readonly [left: number, front: number, right: number, back: number];
export type Floor = Exclude<Surface, 'snow'>;
/** Something that sounds: where, how high over the floor, and how much louder than others of its kind, decibels. */
export type Spot = readonly [kind: Kind, right: number, back: number, up: number, more?: number];

/** One room. `live` is how much of it answers: 0 carpet, curtains and a sofa, 1 nothing but tiles; from a third on it rings as a bare room does. */
export interface Room { box: Box[]; floor: Floor; live: number;
  /** Under the roof, over all the others. */
  upper?: boolean;
  /** What a builder calls a thing in here, where that is not what it is in the rest of the house. */
  called?: Partial<Record<string, Kind>> }
/** An open doorway or arch: from one end of it to the other, which rooms it joins, and what a sound loses on its way round its corner, 1 for a whole wall. */
export interface Way { a: readonly [number, number]; b: readonly [number, number]; joins: readonly [string, string]; costs: number;
  /** Shut until somebody has done that (world/deeds.ts), and what it costs then. */
  opens?: { by: string; costs: number } }
/** A board or a tread that gives, always with the same voice: where, how far round it, which of the recorded ones, how fast that is played, and decibels. */
export interface Board { at: readonly [number, number]; reach: readonly [number, number]; voice: number; rate: number; loud: number; upper?: boolean }
/** One tread, or a landing between two flights: where, how high over the ground floor, and its voice if it has one. */
export interface Tread { box: Box; up: number; board?: Board }
/** Its treads from the lowest up. */
export type Flight = Tread[];
/** How a room answers: seconds until nothing is left, how soon it dies away, how much of the treble lives on, and the first walls. */
export interface Answer { long: number; fades: number; open: number; first: readonly (readonly [at: number, loud: number])[] }

/** A house one can walk into, as the ear knows it. */
export interface House {
  /** What counts as indoors. */
  extent: Box;
  /** Metres from the snow at the front up to the floor. */
  floor: number;
  /** The front door, which stands open. */
  door: readonly [number, number];
  /** And those at the back, that stand open too (floors.ts finds them). */
  backs?: (readonly [number, number])[];
  /** The first that holds a spot is where it is. */
  rooms: Record<string, Room>;
  /** What divides it: either `lines`, inner walls that run right through the house (at so much to the right, at so much to the back), or `ways`, the doorways a sound has to find. */
  lines?: { right: number[]; back: number[] };
  ways?: Way[];
  /** What is left of the street through its walls (Hz, decibels), and what comes through the old glass beside a window. */
  shell: { hz: number; loud: number; panes?: { at: readonly [number, number]; hz: number; loud: number }[] };
  /** Metres from this floor to the one over it, where one can go up; and what is left of the street there, with little between one and the weather. */
  above?: number;
  attic?: House['shell'];
  /** Rooms full of cloth, and rooms without any; how much of what sounds there goes into it, and of one's own boots, decibels. */
  soft: Answer & { room: number; boots: number };
  hard?: Answer & { room: number; boots: number };
  /** Its floors against those of any other house: decibels, and how much deeper they sound. */
  tread?: { loud: number; rate: number };
  /** Where they creak. Without any, a board anywhere gives a little now and then. */
  boards?: Board[];
  /** Its stairs, read off the floors: nobody writes them down. */
  flights?: Flight[];
  /** What a builder may call a thing, and what it is here. */
  called: Partial<Record<string, Kind>>;
  /** What sounds in it, unless its own list (out/kit/NAME_in.json) has something of that kind. */
  has: Spot[];
  /** What is not heard in it, whoever names it; with a place, only there: the house as it was before one could go in still speaks of its clock. */
  not?: readonly (readonly [kind: string, right?: number, back?: number])[];
}

/** By their names among the lots. */
export const HOUSES: Record<string, House> = {
  // A ranch of 1965: carpet, curtains, thin inner walls, a furnace with a fan. Its television is plugged into the camcorder, so what comes out of it is whoever holds that.
  ladder: {
    extent: [-9, 0, 3.9, 7.6], floor: 0.38, door: [0, 0],
    rooms: {
      kitchen: { box: [[-1.85, 4.35, 3.9, 7.6]], floor: 'lino', live: 0 }, laundry: { box: [[1, 0.18, 3.9, 4.35]], floor: 'lino', live: 0 }, entry: { box: [[-0.7, 0.18, 1, 1.72]], floor: 'tile', live: 0 },
      bath: { box: [[-6, 0.18, -4.5, 3.3]], floor: 'tile', live: 0.9 }, rest: { box: [[-9, 0.18, 3.9, 7.6]], floor: 'carpet', live: 0 },
    },
    // Right of the living room, left of it, and between front and back.
    lines: { right: [1, -4.45], back: [4.35] },
    shell: { hz: 330, loud: -7 },
    soft: { long: 0.3, fades: 0.052, open: 0.5, first: [[0.0052, 0.5], [0.0081, -0.36], [0.0127, 0.3], [0.0189, 0.2]], room: -11, boots: -8 },
    hard: { long: 0.36, fades: 0.085, open: 0.85, first: [[0.0036, 0.55], [0.0061, -0.42], [0.0088, 0.38], [0.0131, 0.28]], room: -13, boots: -10 },
    called: { hum: 'fridge', furnace: 'duct', tv: 'feed' },
    has: [['feed', -3.87, 2.75, 0.75], ['clock', 1.7, 6.95, 2.27], ['fridge', 0.45, 7.2, 0.3], ['duct', -2.2, 6.6, 0.6], ['monitor', -8.74, 5.05, 1], ['babyphone', -2.4, 2.8, 0.47], ['tap', -4.65, 0.55, 0.51, -4], ['strings', -1.46, 0.97, 1.15], ['draft', 0, 0.1, 0.17]],
  },
  // A cape of 1948 (tools/gran/gplan.py): plaster and oak, doors that stand open, steam in the pipes, single panes behind lace. Quieter than the other one, and it answers more.
  grandmother: {
    extent: [-4.7, 0, 5.1, 7.3], floor: 0.48, door: [0, 0],
    rooms: {
      living: { box: [[1, 0.18, 4.92, 4.5]], floor: 'wood', live: 0, called: { clock: 'mantel' } }, dining: { box: [[1.85, 4.5, 4.92, 7.12]], floor: 'wood', live: 0.3 }, kitchen: { box: [[-2.98, 4.87, 1.85, 7.12], [0.2, 4.5, 1.85, 4.92]], floor: 'lino', live: 0.6 },
      landing: { box: [[0.05, 4.27, 1, 5.25]], floor: 'wood', live: 0.4, upper: true }, girls: { box: [[-4.52, 1.25, 0.05, 6.05], [-2.9, 0.83, -1.8, 1.25]], floor: 'wood', live: 0.2, upper: true }, boys: { box: [[1, 1.25, 4.92, 6.05], [2.2, 0.83, 3.3, 1.25]], floor: 'wood', live: 0.2, upper: true },
      stairs: { box: [[0.1, 1.45, 0.98, 4.27]], floor: 'carpet', live: 0.4 }, hall: { box: [[-0.9, 0.18, 1, 4.87], [-3, 3.82, -0.85, 4.87]], floor: 'wood', live: 0.42 },
      bedroom: { box: [[-4.52, 0.18, -2.2, 3.82], [-2.35, 2.45, -1.95, 3.82]], floor: 'wood', live: 0 }, sewing: { box: [[-2.2, 0.18, -0.9, 2.4]], floor: 'wood', live: 0.25 }, bath: { box: [[-4.52, 3.82, -3, 7.12]], floor: 'tile', live: 1 },
    },
    ways: [
      { a: [1, 0.4], b: [1, 1.32], joins: ['hall', 'living'], costs: 0.75 }, { a: [2.2, 4.5], b: [3.8, 4.5], joins: ['living', 'dining'], costs: 0.5 }, { a: [1.85, 5.3], b: [1.85, 6.1], joins: ['dining', 'kitchen'], costs: 0.75 },
      { a: [-0.775, 4.87], b: [0.025, 4.87], joins: ['hall', 'kitchen'], costs: 0.75 }, { a: [-2.88, 3.82], b: [-2.08, 3.82], joins: ['hall', 'bedroom'], costs: 0.9 }, { a: [-3, 3.945], b: [-3, 4.745], joins: ['hall', 'bath'], costs: 0.9 },
      { a: [-0.9, 1.45], b: [-0.9, 2.25], joins: ['hall', 'sewing'], costs: 0.9 }, { a: [0.1, 1.45], b: [0.95, 1.45], joins: ['hall', 'stairs'], costs: 0 },
      // Between the balusters, as far as they go; then the head of the flight, and the doors under the roof.
      { a: [0.07, 1.45], b: [0.07, 3.07], joins: ['hall', 'stairs'], costs: 0 }, { a: [0.1, 4.27], b: [0.95, 4.27], joins: ['stairs', 'landing'], costs: 0.35 }, { a: [0.05, 4.36], b: [0.05, 5.06], joins: ['landing', 'girls'], costs: 0.8 }, { a: [1, 4.36], b: [1, 5.06], joins: ['landing', 'boys'], costs: 0.8 },
    ],
    above: 2.7, attic: { hz: 300, loud: -10, panes: [{ at: [-2.35, 0.8], hz: 1100, loud: -9 }, { at: [2.75, 0.8], hz: 1100, loud: -9 }, { at: [-4.6, 3.65], hz: 1000, loud: -10 }] },
    // Lath and plaster keeps more out than board does; the front window lets a little of the street in again.
    shell: { hz: 240, loud: -12, panes: [{ at: [2.9, 0.1], hz: 1150, loud: -10 }, { at: [-3.45, 0.1], hz: 900, loud: -11 }, { at: [-1.5, 0.1], hz: 900, loud: -11 }, { at: [3.1, 7.2], hz: 800, loud: -11 }, { at: [-2.3, 7.2], hz: 850, loud: -11 }, { at: [-4.6, 5.15], hz: 800, loud: -11 }, { at: [5, 5.15], hz: 800, loud: -11 }] },
    soft: { long: 0.34, fades: 0.06, open: 0.56, first: [[0.0061, 0.5], [0.0094, -0.38], [0.0143, 0.32], [0.0212, 0.22]], room: -11, boots: -7 },
    hard: { long: 0.42, fades: 0.11, open: 0.9, first: [[0.0038, 0.55], [0.0057, -0.45], [0.0083, 0.4], [0.0124, 0.32], [0.0167, -0.25]], room: -13, boots: -9 },
    tread: { loud: -1, rate: 0.93 },
    boards: [
      // Where forty years of slippers have gone: before the door, along the passage, on the way to her chair, before the arch, round the table, by the bed.
      { at: [-0.12, 1.15], reach: [0.5, 0.24], voice: 3, rate: 0.92, loud: -11 }, { at: [-0.4, 2.72], reach: [0.5, 0.26], voice: 5, rate: 0.8, loud: -9 }, { at: [-0.42, 4.25], reach: [0.5, 0.24], voice: 4, rate: 0.98, loud: -13 },
      { at: [1.7, 1.25], reach: [0.3, 0.42], voice: 4, rate: 0.84, loud: -10 }, { at: [2.75, 2.45], reach: [0.34, 0.34], voice: 3, rate: 0.76, loud: -12 }, { at: [2.95, 4.2], reach: [0.55, 0.26], voice: 5, rate: 0.94, loud: -10 },
      { at: [2.3, 5.55], reach: [0.32, 0.34], voice: 3, rate: 1.06, loud: -14 }, { at: [-1.75, 4.35], reach: [0.34, 0.4], voice: 4, rate: 0.9, loud: -11 }, { at: [-2.5, 3.3], reach: [0.36, 0.3], voice: 5, rate: 0.86, loud: -12 },
      { at: [-2.85, 1.5], reach: [0.34, 0.34], voice: 3, rate: 0.84, loud: -14 }, { at: [-1.35, 1.65], reach: [0.32, 0.36], voice: 4, rate: 1.05, loud: -14 }, { at: [-0.4, 5.35], reach: [0.4, 0.26], voice: 3, rate: 0.7, loud: -16 },
      // The first two steps; further up the sixth and the tenth, which her children knew to step over; then the landing, the boards by the doors and between the beds.
      { at: [0.52, 1.57], reach: [0.5, 0.13], voice: 1, rate: 0.96, loud: -9 }, { at: [0.52, 1.8], reach: [0.5, 0.13], voice: 2, rate: 0.88, loud: -7 }, { at: [0.52, 2.74], reach: [0.5, 0.12], voice: 1, rate: 0.8, loud: -7 }, { at: [0.52, 3.68], reach: [0.5, 0.12], voice: 2, rate: 0.74, loud: -8 },
      { at: [0.5, 4.6], reach: [0.4, 0.25], voice: 4, rate: 0.82, loud: -10, upper: true }, { at: [-0.7, 4.5], reach: [0.4, 0.4], voice: 5, rate: 0.78, loud: -9, upper: true }, { at: [-2.3, 3.6], reach: [0.36, 0.36], voice: 3, rate: 0.88, loud: -11, upper: true },
      { at: [-2.35, 1.6], reach: [0.4, 0.3], voice: 4, rate: 0.95, loud: -12, upper: true }, { at: [1.7, 4.4], reach: [0.4, 0.4], voice: 3, rate: 0.72, loud: -9, upper: true }, { at: [2.9, 2.9], reach: [0.36, 0.36], voice: 5, rate: 0.9, loud: -11, upper: true },
    ],
    called: { hum: 'icebox', fridge: 'icebox', furnace: 'radiator', clock: 'alarm', fire: 'embers' },
    has: [['mantel', 4.6, 3.65, 1.25], ['embers', 4.95, 3.65, 0.2], ['radiator', 2.9, 0.4, 0.4], ['radiator', 3.1, 6.95, 0.4], ['radiator', 1.65, 6.6, 0.4], ['radiator', -3.45, 0.4, 0.4], ['radiator', -4.35, 5.15, 0.4],
      ['kettle', -0.45, 6.6, 0.95], ['icebox', -2.42, 5.27, 0.3], ['pane', 2.9, 0.2, 1.3], ['line', 3.45, 1.36, 0.63], ['alarm', -2.49, 1.06, 1.26], ['draft', 0, 0.1, 0.17],
      // Upstairs the small door to the eaves stands ajar, and over the other room the wind goes across the chimney.
      ['eaves', -1.39, 6, 3.2], ['eaves', 4.5, 3.6, 4.6]],
    // The clock in the shell's own list, by the window; and the television is turned down, so that she would hear the telephone.
    not: [['clock', 3, 1], ['tv']],
  },
  // Another cape (tools/blue/bplan.py, out/v4/blue/BLUE.md), and the quietest house of the street: warm water in the pipes, a small clock, in the living room a record that ran out long ago; and in hers somebody at the piano, until one gets there.
  blue: {
    extent: [-4.9, 0, 4.8, 7.3], floor: 0.45, door: [0, 0],
    rooms: {
      living: { box: [[1, 0.18, 4.62, 4.05]], floor: 'carpet', live: 0 }, kitchen: { box: [[0, 4.05, 4.62, 7.12], [-0.4, 5.21, 0, 7.12]], floor: 'lino', live: 0.5 }, hall: { box: [[-1, 0.18, 1, 2.05], [-1, 2, 0, 5.16], [-1.95, 4, -1, 5.16]], floor: 'wood', live: 0.42 },
      music: { box: [[-4.72, 0.18, -1, 3.05]], floor: 'wood', live: 0.2 }, closet: { box: [[-4.64, 3.15, -3.5, 3.95]], floor: 'wood', live: 0 }, bedroom: { box: [[-4.72, 3.95, -1.95, 7.12]], floor: 'carpet', live: 0 }, bath: { box: [[-1.95, 5.16, -0.4, 7.12]], floor: 'tile', live: 1 },
    },
    ways: [
      { a: [1, 1], b: [1, 1.86], joins: ['hall', 'living'], costs: 0.75 }, { a: [3, 4.05], b: [4.4, 4.05], joins: ['living', 'kitchen'], costs: 0.5 }, { a: [0, 4.175], b: [0, 5.035], joins: ['hall', 'kitchen'], costs: 0.75 }, { a: [-1, 2.115], b: [-1, 2.975], joins: ['hall', 'music'], costs: 0.85 },
      { a: [-1.95, 4.1], b: [-1.95, 4.96], joins: ['hall', 'bedroom'], costs: 0.9 }, { a: [-1.385, 5.16], b: [-0.525, 5.16], joins: ['hall', 'bath'], costs: 0.9 }, { a: [-4.47, 3.95], b: [-3.71, 3.95], joins: ['bedroom', 'closet'], costs: 1.4 },
    ],
    shell: { hz: 230, loud: -17, panes: [{ at: [-3.55, 0.1], hz: 850, loud: -14 }, { at: [-1.65, 0.1], hz: 850, loud: -14 }, { at: [2.65, 0.1], hz: 900, loud: -13.5 }, { at: [-2.8, 7.2], hz: 800, loud: -14 }, { at: [2, 7.2], hz: 800, loud: -14 }, { at: [-4.8, 2.25], hz: 800, loud: -14 }, { at: [4.7, 5.05], hz: 800, loud: -14 }] },
    soft: { long: 0.32, fades: 0.056, open: 0.54, first: [[0.0058, 0.5], [0.0089, -0.37], [0.0136, 0.31], [0.0203, 0.21]], room: -11, boots: -7.5 },
    hard: { long: 0.4, fades: 0.1, open: 0.88, first: [[0.0037, 0.55], [0.0059, -0.44], [0.0085, 0.39], [0.0127, 0.31]], room: -13, boots: -9.5 },
    tread: { loud: -1.5, rate: 0.95 },
    boards: [
      { at: [-0.15, 1.25], reach: [0.5, 0.24], voice: 4, rate: 0.86, loud: -13 }, { at: [-0.5, 3.3], reach: [0.5, 0.26], voice: 3, rate: 0.78, loud: -11 }, { at: [-1.5, 4.55], reach: [0.34, 0.45], voice: 5, rate: 0.84, loud: -13 },
      // In her room: inside the door, and behind the bench, where he stands to listen.
      { at: [-1.6, 2.1], reach: [0.36, 0.4], voice: 4, rate: 0.94, loud: -11 }, { at: [-2.5, 1.7], reach: [0.34, 0.36], voice: 3, rate: 0.88, loud: -12 },
    ],
    called: { hum: 'fridge', furnace: 'baseboard', radiator: 'baseboard', music: 'runout', clock: 'shelfclock' },
    has: [['runout', 2.2, 3.78, 0.7], ['shelfclock', 1.12, 3.1, 1.25], ['piano', -3.25, 2.75, 1.1], ['fridge', 1.34, 4.45, 0.3, -9], ['baseboard', 2.65, 0.25, 0.1], ['baseboard', 4.55, 1.05, 0.1], ['baseboard', -3.55, 0.25, 0.1], ['baseboard', -1.65, 0.25, 0.1], ['baseboard', -2.8, 7.05, 0.1], ['baseboard', 3.95, 7.05, 0.1], ['draft', 0, 0.1, 0.17]],
    // The record as it stood while one could only look in; its room is gone.
    not: [['music', 3.36, 3.85], ['tv']],
  },
};

/** What is particular about a house that is otherwise read off its floors; `empty` is how much more of it answers than of a furnished one, 0 to 1. */
export const LIKE: Record<string, Partial<House> & { empty?: number;
  /** A doorway that is none until a deed has been done, which side of it, and rooms that answer more or less than their floors say: each by a spot in it. */
  shut?: { at: readonly [number, number]; by: string }; live?: readonly (readonly [right: number, back: number, live: number])[] }> = {
  // Where the party is always next door (party.ts): the record in the living room, the band among the garage's things; and each room with what somebody has only just let go of.
  party: {
    called: { music: 'disc', hum: 'amp', timer: 'selftimer', ice: 'tub', clock: 'mantel', drip: 'tap', line: 'receiver' },
    // The shell still names the record player that stood in the window before one could go in. And the ice in the washing machine has a drum of its own round it.
    not: [['tv'], ['furnace'], ['music', 3.9, 0.5], ['ice', 7.16, 7.27]], live: [[-8, 4, 0.7], [8, 2, 0], [3, 2, 0]],
    has: [['band', -8.3, 1.1, 1], ['pan', -6.16, 6.2, 0.95], ['drum', 7.16, 7.27, 0.86], ['nextdoor', 3.4, 2.4, 0.8], ['nextdoor', -4.35, 1.4, 0.8], ['nextdoor', -8.2, 4.4, 0.7], ['nextdoor', 3.4, 6, 0.6]],
  },
  // Books to the ceiling; and behind them a room so full of paper that nothing in it answers.
  candles: { called: { hum: 'fridge' }, not: [['tv'], ['music'], ['clock']], shut: { at: [-1.7, 6], by: 'up' }, live: [[-0.8, 7, 0], [-4, 4, 0]] },
  // The signalman's: his train is heard where it is (engine.ts), and there is a box of relays under the table it runs on. On his bench the radio is low: somebody sleeps upstairs, or will.
  engineer: { called: { hum: 'relay' }, not: [['tv'], ['railway'], ['music']], has: [['benchradio', -3.52, 3.13, 1.02, 3], ['sleeper', -0.4, 2.8, 3.2]] },
  // Just moved in: a mattress, boxes, bare oak where the carpets were, and their refrigerator is the second somebody else has had.
  couple: { empty: 0.25, called: { hum: 'icebox', fridge: 'icebox', furnace: 'duct', clock: 'shelfclock' }, has: [['nightradio', 5.6, 7.3, 1]] },
  // Nobody has heated it since November. The refrigerator stands open, there are sheets over everything, and the wind has the house to itself; and a lamp on a timer, and a tap.
  dark: { empty: 0.3, shell: { hz: 230, loud: -10 }, called: { clock: 'timer' }, has: [['timer', 2.26, 3.5, 0.3], ['tape', 2.26, 3.4, 0.95], ['tap', 2.75, 0.42, 1]], not: [['fridge'], ['hum'], ['furnace'], ['duct'], ['radiator'], ['tv'], ['music']] },
};

const holds = (b: Box, right: number, back: number) => right >= b[0] && right <= b[2] && back >= b[1] && back <= b[3];
/** The tread at a spot, for feet about so high; its number in its flight, from 1. */
export function stair(h: House, right: number, back: number, up: number): { tread: Tread; number: number; of: number } | null {
  for (const f of h.flights ?? []) for (const [i, tread] of f.entries()) if (holds(tread.box, right, back) && Math.abs(tread.up - up) < 0.6) return { tread, number: i + 1, of: f.length };
  return null;
}
export const indoors = (h: House, right: number, back: number): boolean => right > h.extent[0] && right < h.extent[2] && back > h.extent[1] && back < h.extent[3];
/** Which side of a wall something is on, with a step's width of doorway between. */
const side = (at: number, wall: number) => smooth(wall - 0.5, wall + 0.5, at);

/** Right, back, and metres over the ground floor: where feet are, or where a thing is. */
export type Where = readonly [right: number, back: number, up?: number];
/** Ears, over the feet. */
export const EARS = 1.62;
/** What lies between a sound and the ears: how many walls, and how far round it comes; and where from, if that is a doorway and not the thing itself. */
export interface Between { apart: number; far?: number; from?: readonly [number, number] }

/** Its rooms, and how sound gets from one to another. */
export class Rooms {
  private names: string[];
  /** From room to room, every way there is, as the doorways it goes through. */
  private routes = new Map<string, Way[][]>();

  constructor(readonly house: House) {
    this.names = Object.keys(house.rooms);
    for (const from of this.names) {
      const walk = (at: string, been: string[], way: Way[]): void => {
        const key = `${from} ${at}`;
        this.routes.set(key, [...(this.routes.get(key) ?? []), way]);
        for (const w of house.ways ?? []) {
          const next = w.joins[0] === at ? w.joins[1] : w.joins[1] === at ? w.joins[0] : null;
          if (next && !been.includes(next)) walk(next, [...been, next], [...way, w]);
        }
      };
      walk(from, [from], []);
    }
  }

  /** Whether something so high stands on the upper floor; whoever climbs is there with the last step. */
  private upper(up: number): boolean { return !!this.house.above && up > this.house.above - 0.12; }

  /** The room at a spot, or the nearest one on that floor: thresholds and walls belong to nobody. `feet`: somebody stands there. A thing may be on a shelf; whoever is between two floors is on the stairs, also where the hall goes on beneath. */
  at(right: number, back: number, up = 0, feet = false): string {
    const upper = this.upper(up), climbing = feet && !upper && !!this.house.above && up > 0.35 && this.names.some((n) => n.startsWith('stairs'));
    let near = Infinity, found = this.names[0];
    for (const name of this.names) if (climbing ? name.startsWith('stairs') || this.house.rooms[name].upper : !!this.house.rooms[name].upper === upper) for (const b of this.house.rooms[name].box) {
      if (holds(b, right, back)) return name;
      const d = Math.hypot(Math.max(b[0] - right, 0, right - b[2]), Math.max(b[1] - back, 0, back - b[3]));
      if (d < near) { near = d; found = name; }
    }
    return found;
  }

  between([right, back, up = 0]: Where, [r, b, high = 0]: Where): Between {
    const { lines, above } = this.house;
    if (lines) return { apart: lines.right.reduce((sum, w) => sum + Math.abs(side(right, w) - side(r, w)), 0) + lines.back.reduce((sum, w) => sum + Math.abs(side(back, w) - side(b, w)), 0) };
    const ways = this.routes.get(`${this.at(right, back, up, true)} ${this.at(r, b, high)}`) ?? [], loses = (apart: number, far: number) => 4.5 * apart + 15 * Math.log10(Math.max(far, 1.2));
    let best: Between = { apart: 0 }, least = Infinity;
    // Up or down as well, or a sound would leap as one passes a threshold.
    const rise = up + EARS - high;
    // Where nobody knows the way from one to the other, there are walls.
    if (!ways.length) best = { apart: 3, far: Math.hypot(right - r, back - b, rise) };
    if (above) {
      // Boards and plaster are all there is between two floors. On the stairs that way opens as one climbs, or closes.
      const roof = this.upper(high), climbed = smooth(0.4, 0.95, up / above), t = roof ? 1 - climbed : climbed;
      if (t > 0) { const apart = 2.3 + 4 * (1 - t), far = Math.hypot(right - r, back - b, rise); best = { apart, far }; least = loses(apart, far); }
    }
    // Two rooms may be joined on both sides of the house. The ear takes what loses least from where it is, so nothing leaps as one steps through a door.
    for (const way of ways) {
      if (!way.length) return { apart: 0 };
      let apart = 0, far = 0, from: [number, number] | undefined, last: [number, number] = [right, back];
      for (const { a, b: c, costs } of way) {
        // Where the straight line to it would pass, or the nearer post. In the doorway itself nothing is between.
        const near = (p: readonly [number, number]): [number, number] => { const u = c[0] - a[0], v = c[1] - a[1], t = clamp(((p[0] - a[0]) * u + (p[1] - a[1]) * v) / (u * u + v * v)); return [a[0] + u * t, a[1] + v * t]; };
        const own = near([right, back]), at = near(last);
        apart += costs * smooth(0, 1.1, Math.hypot(own[0] - right, own[1] - back));
        far += Math.hypot(at[0] - last[0], at[1] - last[1]);
        from ??= at; last = at;
      }
      far = Math.hypot(far + Math.hypot(r - last[0], b - last[1]), rise);
      const lost = loses(apart, far);
      if (lost < least) { least = lost; best = { apart, far, from }; }
    }
    return best;
  }

  /** The board one has just set foot on, and how squarely, 0 to 1. */
  board(right: number, back: number, up = 0): { board: Board; how: number } | null {
    for (const board of this.house.boards ?? []) {
      if (!!board.upper !== this.upper(up)) continue;
      const off = Math.hypot((right - board.at[0]) / board.reach[0], (back - board.at[1]) / board.reach[1]);
      if (off < 1) return { board, how: 1 - 0.5 * off * off };
    }
    return null;
  }

  /** What is underfoot, roughly: the page knows it from the floors themselves. */
  surface(right: number, back: number, up = 0): Surface { return back < 0.18 ? 'snow' : this.house.rooms[this.at(right, back, up, true)].floor; }
}
