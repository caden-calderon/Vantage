import { Dial, clamp, smooth } from './shelf';
import type { Listener } from './soundscape';

export type Kind = 'tv' | 'music' | 'furnace' | 'hum' | 'clock' | 'creak' | 'train' | 'payphone' | 'hinge' | 'spruce'
  // Behind other people's windows (stories.ts).
  | 'party' | 'runout' | 'railway' | 'mantel' | 'fire' | 'static'
  // In the house one can walk into (home.ts).
  | 'fridge' | 'duct' | 'monitor' | 'strings' | 'draft' | 'feed'
  // In the grandmother's (widow.ts).
  | 'radiator' | 'icebox' | 'kettle' | 'embers' | 'pane' | 'line' | 'alarm' | 'eaves'
  // In the quiet man's (quiet.ts, tuner.ts).
  | 'baseboard' | 'piano' | 'shelfclock';
/** What a television has on, where a house knows it. */
export type Show = 'comedy' | 'film' | 'weather';
/** Something that sounds, in the world's metres, and the circuit it hangs on. */
export interface Source { kind: Kind; x: number; y: number; z: number; circuit: number; show?: Show;
  /** How much louder than others of its kind, decibels; and whether it hangs on the mains though its kind does not, as a fire on a television does. */
  more?: number; wired?: boolean }

/** Where something lies from the ears: metres off, metres over the ground, and how far to the right and ahead, each -1 to 1. */
export interface Bearing { d: number; flat: number; right: number; ahead: number }

export const round = (v: number, whole: number) => v - Math.round(v / whole) * whole;

/** The nearest copy of a point, in a world that repeats every tile. */
export function bearing(s: { x: number; y: number; z: number }, who: Listener, tile: readonly [number, number]): Bearing {
  const dx = round(s.x - who.x, tile[0]), dz = round(s.z - who.z, tile[1]), flat = Math.hypot(dx, dz), c = Math.cos(who.yaw), n = Math.sin(who.yaw);
  return { d: Math.hypot(flat, s.y - who.y), flat, right: (dx * c - dz * n) / Math.max(flat, 0.3), ahead: (-dx * n - dz * c) / Math.max(flat, 0.3) };
}

/** Right and ahead of something known only by its direction, counted as the walker's yaw is. */
export const toward = (direction: number, who: Listener): number => -Math.sin(direction - who.yaw);

const fract = (v: number) => v - Math.floor(v);
/** The same thing always has the same quirks, 0 to 1. */
export const quirk = (s: Source, n: number): number => fract(Math.sin(s.x * 12.9898 + s.z * 78.233 + n * 37.719) * 43758.5453);

/** What a sound is told each time it is adjusted. */
export interface Air { now: number; at: Bearing; up: number;
  /** What the ear makes of far, faint things: 1 in the street, more after a while in the dark or among trees. */
  keen: number;
  /** What the trees between leave of them, 0 to 1. */
  through: number;
  /** The wind against its mean. */
  gust: number;
  /** For what stands in a house one can walk into. */
  home: Threshold | null;
}

/** Where the ears are against a house one can walk into: `within` 0 outside to 1 inside, `ajar` how much comes out to them by its open front door, `apart` how many of its own walls lie between,
 * and `far` how many metres it is round them, where that is known. */
export interface Threshold { within: number; ajar: number; apart: number; far?: number }

/**
 * One thing sounding somewhere: whatever goes into `input` is dulled, set to its loudness, cut off with the mains and placed to the left or right.
 * `reach` is where it is lost altogether.
 */
export abstract class Place {
  protected input: GainNode;
  private near: BiquadFilterNode;
  private far: BiquadFilterNode;
  private juice: GainNode;
  private loud: GainNode;
  private pan: StereoPannerNode;
  private dials: { near: Dial; far: Dial; loud: Dial; pan: Dial };
  private wasUp = -1;
  /** What the mains gives, for what does not simply stop without it. */
  protected volts = 1;

  constructor(protected ctx: BaseAudioContext, out: AudioNode, readonly source: Source, readonly reach: number) {
    const lowpass = (q: number) => { const f = ctx.createBiquadFilter(); f.type = 'lowpass'; f.Q.value = q; return f; };
    this.input = ctx.createGain(); this.near = lowpass(0.35); this.far = lowpass(0.35); this.juice = ctx.createGain(); this.loud = ctx.createGain(); this.pan = ctx.createStereoPanner();
    this.juice.gain.value = this.loud.gain.value = 0;
    this.input.connect(this.near).connect(this.far).connect(this.juice).connect(this.loud).connect(this.pan).connect(out);
    this.dials = { near: new Dial(this.near.frequency, 0.15, true), far: new Dial(this.far.frequency, 0.15, true), loud: new Dial(this.loud.gain, 0.2), pan: new Dial(this.pan.pan, 0.1) };
    this.dials.loud.set(0, ctx.currentTime);
  }

  /** How loud it is from here and how dull, two cutoffs in Hz. */
  protected abstract heard(air: Air): { loud: number; near: number; far: number };
  /** Plays on. `up` is what the mains gives it, 1 for what needs none. */
  protected abstract run(air: Air): void;
  /** Seconds in which it comes up with the mains. */
  protected rise = 0.12;
  /** And in which it is gone with them: a voice at once, a fan when it has run down. */
  protected ends = 0.055;
  /** For what is wound up, or swings by itself. */
  protected mains = true;

  update(air: Air): void {
    const { now, at } = air, { loud, near, far } = this.heard(air), up = this.mains ? air.up : 1;
    this.volts = air.up;
    this.dials.near.set(near, now); this.dials.far.set(far, now);
    this.dials.loud.set(loud * smooth(this.reach, this.reach * 0.62, at.d), now);
    // Close by, something fills both ears.
    this.dials.pan.set(clamp(at.right * 0.8 * smooth(0.2, 2.5, at.flat), -0.8, 0.8), now);
    const power = this.power(up, now);
    if (Math.abs(power - this.wasUp) > 0.01 || (power === 0 && this.wasUp !== 0)) {
      const first = this.wasUp < 0;
      if (first) this.juice.gain.setValueAtTime(power, now); else this.juice.gain.setTargetAtTime(power, now, power > this.wasUp ? this.rise : this.ends);
      this.wasUp = power;
    }
    this.run({ ...air, up: power });
  }

  /** What it makes of the mains; some take a while to start. */
  protected power(up: number, _now: number): number { return smooth(0.1, 0.55, up); }

  /** The mains goes: a quarter of a second, not the next adjustment. */
  cut(now: number): void {
    if (!this.mains) return;
    this.juice.gain.cancelAndHoldAtTime?.(now);
    this.juice.gain.setTargetAtTime(0, now, this.ends);
    this.wasUp = 0;
  }

  /** Fades out over so many seconds; `stop` must follow. */
  leave(now: number): void { this.dials.loud.set(0, now); }

  stop(): void { for (const n of [this.input, this.near, this.far, this.juice, this.loud, this.pan]) n.disconnect(); }
}

/** Decibels lost from `from` metres on, `by` for every tenfold. */
export const fall = (d: number, from: number, by = 20): number => -by * Math.log10(Math.max(d, from) / from);
