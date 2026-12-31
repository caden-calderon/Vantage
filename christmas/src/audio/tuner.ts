import { Clock, Indoors } from './indoors';
import type { Air, Source } from './place';
import { type Shelf, db, release } from './shelf';

/** Metres to go to the piano at which it has stopped: a step and a half before the door of her room, or out of doors near its window, which is as far as that and yet a long way round by the front door. */
const DOOR = 3.5, GLASS = 4.8, ROUND = 6.3;
/** Metres from it, out in the street, at which one counts as gone; and for how long one has to be, seconds. */
const GONE = 11, AGAIN = [65, 125];
/** Hundredths of a semitone: how far off a string is that he takes up, and when it is true. */
const OFF = [4, 8.5], TRUE = 0.22;
/** Seconds a note of it can be heard. */
const RINGS = 5.2;
/** The deed of having been in the living room or at the table after hers. */
const AWAY = 'blue/away';
/** Decibels of the open strings against a blow of his, and seconds before they answer again. */
const STIRRED = 9, REST = 1.4;

/** What it was at when it was last heard: it goes on whether one is near enough or not. `out` is since when the visitor has been gone. */
interface State { clean?: boolean; stopped: boolean; out: number; wait: number }
const LEFT = new WeakMap<Source, State>();

/**
 * Somebody is tuning her piano. One note high up, struck softly, and again, every few seconds: two strings of it a hair apart, so that it beats, and from blow to blow the beats come slower, until it stands still. Now and
 * then the note an octave under it, to compare; or a rest, in which the lever creaks on its pin. Then the next string. When one gets to the door it has stopped, and the last note is still in the air. It does not begin
 * again before one has been gone for a while. Nobody needs current for it.
 */
export class Tuner extends Indoors {
  private state: State;
  private next: number;
  private cents: number;
  /** Blows still to come on a string that is true, or to compare. */
  private rest = 0;
  private notes: { gain: GainNode; at: number; low: boolean }[] = [];

  /** A foot has come down on a floor in some house, this hard, 0 to 1; and until when nobody here may make a sound, because the telephone speaks. */
  static trod = 0;
  static hush = 0;
  /** When its strings last answered, and whether somebody stood in the room. */
  private stirred = -9;
  private here = false;
  /** Until when its last note is in the air, and whether somebody is at it. */
  private static sounds = 0;
  private static plays = false;
  /** Whether nothing is heard of it any more: the telephone waits for that. */
  static rests(now: number): boolean { return !Tuner.plays && now > Tuner.sounds; }

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number, private done: ReadonlySet<string>) {
    super(ctx, out, source, 40);
    Tuner.sounds = 0; Tuner.hush = 0; Tuner.trod = 0;
    this.base = -13; this.by = 17; this.close = -19; this.thins = 13; this.wall = [900, 1500, 2600, 2600]; this.mains = false;
    this.state = LEFT.get(source) ?? { stopped: false, out: 0, wait: 0 };
    LEFT.set(source, this.state);
    // Halfway through one string already.
    this.cents = 1.5 + 4 * random();
    this.next = ctx.currentTime + 1 + 4 * random();
  }

  protected run({ now, at, home }: Air): void {
    const { state, random } = this, within = home?.within ?? 0, d = within > 0.3 ? home?.far ?? at.d : at.d;
    Tuner.plays = !state.stopped;
    if (state.stopped) {
      this.answers(now, home);
      if (within > 0.05 || at.d < GONE) { state.out = 0; return; }
      state.out ||= now;
      if (now - state.out < state.wait) return;
      state.stopped = false;
      this.cents = this.fresh(); this.rest = 0; this.next = now + 0.5;
    }
    if (within > 0.3 ? d < DOOR : d < GLASS && (home?.far ?? 99) > ROUND) { this.hears(now); return; }
    if (now < this.next) return;
    this.next = now + 4 + 3 * random();
    if (this.rest > 0) {
      // True, or as true as an old one gets: once more to be sure, the octave against it, and a breath before the next.
      this.rest--;
      if (this.rest === 1) this.strike(now, 'low', 0, 0, 0.8);
      else { this.creak(now + 1.2 + 2 * random(), 0.8); this.creak(now + 3.4 + 2 * random(), 1); this.next += 1.5 + 2 * random(); this.cents = this.fresh(); }
      return;
    }
    const was = this.cents;
    // A pull at the lever while it sounds; and sometimes it goes past.
    this.cents *= random() < 0.14 ? -0.4 : 0.5 + 0.38 * random();
    if (Math.abs(this.cents) < TRUE) { this.cents = 0; this.rest = 2; }
    this.strike(now, 'high', was, this.cents, 0.75 + 0.35 * random());
    if (random() < 0.3) this.creak(now + 0.7 + 1.2 * random(), 0.6);
    if (!this.rest && random() < 0.1) this.rest = -1;
    if (this.rest < 0) { this.rest = 0; this.strike(now + 2.1 + 0.6 * random(), 'low', 0, 0, 0.7); }
  }

  /**
   * He has left the dampers off four strings. In her room they give back whatever moves the floor, so softly that one takes it for the house, and most to whoever has just come through the door. And when somebody has gone to
   * sit in the other room for a while and comes in again, the key that stuck is played, once, and is true. While the telephone speaks there is nothing.
   */
  private answers(now: number, home: Air['home']): void {
    const { shelf, random, state } = this, trod = Tuner.trod, here = !!home && home.within > 0.6 && home.apart < 0.15, comes = here && !this.here;
    Tuner.trod = 0; this.here = here;
    if (!here || !trod || now < Tuner.hush) { if (comes) this.here = false; return; }
    if (!state.clean && this.done.has(AWAY)) { state.clean = true; this.stirred = now + 2; this.strike(now + 0.7, 'high', 0, 0, 1.5); return; }
    if (now - this.stirred < REST || now < Tuner.sounds - 2 || !shelf.has('stirred')) return;
    this.stirred = now;
    this.cut1(shelf, 'stirred', Math.floor(random() * shelf.cuts('stirred').length), now + 0.02, db(STIRRED + (comes ? 2 : 0)) * trod * (0.6 + 0.4 * random()), 1);
  }

  private fresh(): number { return (this.random() < 0.5 ? -1 : 1) * (OFF[0] + (OFF[1] - OFF[0]) * this.random()); }

  /** Somebody is coming. What sounds may sound to its end; if nothing does, there is one more, and that one is true: its key stays down. */
  private hears(now: number): void {
    const { state, random } = this, last = this.notes.at(-1);
    Tuner.plays = false;
    state.stopped = true; state.out = 0; state.wait = AGAIN[0] + (AGAIN[1] - AGAIN[0]) * random();
    if (!last || last.low || now - last.at > 2.6) this.strike(now + 0.05, 'high', 0, 0, 0.7);
  }

  /** Two strings of a note under one hammer, the second so many cents off it, and drawn from there to where it stays. */
  private strike(now: number, what: 'high' | 'low', from: number, to: number, loud: number): void {
    const { ctx, shelf, random } = this, cuts = shelf.cuts('piano'), wire = cuts.find((c) => c.what === what)!, blows = cuts.filter((c) => c.what === (what === 'high' ? 'blow' : 'under')), blow = blows[Math.floor(random() * blows.length)], at = now + 0.03;
    Tuner.sounds = at + RINGS;
    const gain = ctx.createGain(), tone = ctx.createBiquadFilter(), rate = (cents: number) => 2 ** (cents / 1200);
    // Softer is duller.
    tone.type = 'highshelf'; tone.frequency.value = 1700; tone.gain.value = -9 + 7 * loud; gain.gain.value = loud;
    tone.connect(gain).connect(this.input);
    // The hammer comes down on strings that still move, and stops them.
    for (const n of this.notes) { n.gain.gain.setTargetAtTime(0, at, n.low === (what === 'low') ? 0.02 : 0.09); }
    this.notes = [{ gain, at, low: what === 'low' }];
    [0, 1].forEach((second) => {
      const string = shelf.source(ctx, 'piano'), much = ctx.createGain();
      much.gain.value = second ? 0.86 : 1;
      if (second) { string.playbackRate.setValueAtTime(rate(from), at); string.playbackRate.setValueAtTime(rate(from), at + 0.9); string.playbackRate.linearRampToValueAtTime(rate(to), at + 1.5 + 0.9 * random()); }
      string.connect(much).connect(tone);
      release(string, much, ...(second ? [tone, gain] : []));
      string.start(at, wire.at, wire.for);
    });
    const knock = shelf.source(ctx, 'piano'), much = ctx.createGain();
    much.gain.value = loud * db(-4); knock.playbackRate.value = 0.94 + 0.08 * random();
    knock.connect(much).connect(this.input);
    release(knock, much);
    knock.start(at, blow.at, blow.for);
  }

  override stop(): void { Tuner.plays = false; super.stop(); }

  /** The pin gives in its block: an oaken peep, for whoever is in the house already. */
  private creak(when: number, loud: number): void {
    const { shelf, random } = this;
    if (shelf.has('creak')) this.cut1(shelf, 'creak', Math.floor(random() * shelf.cuts('creak').length), when, 0.1 * loud * (0.6 + 0.4 * random()), 1.9 + 0.9 * random());
  }
}

/** The clock over his hearth, wound on Sundays: brass, quick and even, a small thing in a room where a record clicks. */
export class Shelfclock extends Clock {
  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, random: () => number) {
    super(ctx, shelf, out, source, random, 7);
    this.size = 1.35; this.beat = 0.5; this.base = -28; this.close = -25;
  }
}
