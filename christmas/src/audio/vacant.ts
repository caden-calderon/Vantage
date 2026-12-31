import { Clock, Indoors } from './indoors';
import type { Air, Source } from './place';
import { Deck, type Shelf, db, release } from './shelf';

/** A plug with clockwork in it, that puts a lamp on and off for people who are away: it runs fast and small, and when its switch falls the whole room hears it. The mains goes and it says nothing: that was not its doing. */
export class Timer extends Clock {
  private was = -1;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, random: () => number) {
    super(ctx, shelf, out, source, random, 9);
    this.size = 1.75; this.beat = 0.2; this.base = -44; this.close = -27; this.wall = [220, 400, 700, 1100];
  }

  protected override run(air: Air): void {
    super.run(air);
    const on = this.volts > 0.5 ? 1 : 0;
    // The street's own cut comes through `cut`, below, before this is asked.
    if (this.was >= 0 && on !== this.was) {
      const relays = this.shelf.cuts('power').flatMap((c, i) => (c.what === 'relay' ? [i] : [])), tinks = this.shelf.cuts('power').flatMap((c, i) => (c.what === 'tink' ? [i] : []));
      this.cut1(this.shelf, 'power', relays[on], air.now + 0.01, db(9), 1.7);
      // The bulb's glass and wire, cooling.
      if (!on) tinks.forEach((i, k) => this.cut1(this.shelf, 'power', i, air.now + 0.5 + 0.9 * k + 0.8 * this.random(), db(-1 - 5 * k), 1.5 + 0.2 * k));
    }
    this.was = on;
  }

  override cut(now: number): void { this.was = 0; super.cut(now); }
}

/** What is on the tape, in the order he said it. A tape has no other. */
const SAID = ['morning', 'easel', 'plants', 'stove', 'cups', 'night', 'side'];
/** Seconds: from the current to a word, and from somebody's step into the kitchen; how long it has been quiet before he says the next thing; in what time the motor comes up, and runs down; and how much of a word is heard twice when it goes on. */
const WAKES = 1.7, STEPS = 1.1, QUIET = 5, COMES = 0.5, FALLS = 0.33, AGAIN = 0.45;
/** Decibels: the tape that runs under what he says. */
const HISS = -8;
/** Walls round which it is still worth his beginning. */
const EARSHOT = 1.7;
/** Which piece comes next, and how many seconds of it have been said: the tape stands where it stopped. */
interface Wound { next: number; at: number; quiet: number }
const WOUND = new WeakMap<Source, Wound>();

/**
 * A flat recorder on the other half of the timer, its key held down for a year. No key moves when the lamp has current, only the motor takes hold, and somebody says where the cups are. One piece for each time one comes in to the light, or it comes on; the
 * switch falls and takes him with it in the middle of a word, and next time he goes on from there. When he has said it all only the tape runs.
 */
export class Tape extends Indoors {
  private wound: Wound;
  private hiss: { node: AudioBufferSourceNode; gain: GainNode } | null = null;
  private word: { node: AudioBufferSourceNode; gain: GainNode; began: number; long: number } | null = null;
  private due = Infinity;
  private inside = false;
  /** Whether one was near enough to see it dark. */
  private seen = false;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source) {
    super(ctx, out, source, 17);
    this.speaks(); this.base = -36; this.close = 0; this.thins = 13; this.wall = [260, 600, 900, 1500];
    this.rise = 0.05; this.ends = 0.3;
    this.wound = WOUND.get(source) ?? { next: 0, at: 0, quiet: -Infinity };
    if (this.wound.quiet > ctx.currentTime) this.wound.quiet = -Infinity;
    WOUND.set(source, this.wound);
  }

  /** One hears that somebody speaks from further round the corners than what he says. */
  protected override heard(air: Air) { const h = super.heard(air); return { ...h, loud: h.loud * db(air.home ? 1 * Math.min(air.home.apart, 3) * air.home.within : 0) }; }

  protected run({ now, up, home }: Air): void {
    const { wound } = this;
    if (up <= 0) { this.seen = true; if (this.hiss) this.stands(now); return; }
    // A lamp that burnt already when one came to the house has not come on for anybody: then it is the step into the kitchen.
    const near = !!home && home.within > 0.4 && home.apart < EARSHOT, here = near && home!.apart < 0.32, steps = here && !this.inside;
    this.inside = here;
    if (!this.hiss) {
      this.runs(now);
      // Halfway through a word he does not wait for anybody.
      if (wound.at) this.says(now + 0.02, true); else if (near && this.seen) this.due = now + WAKES;
    } else if (steps && !this.word && this.due > now + STEPS) this.due = Math.max(now + STEPS, wound.quiet + QUIET);
    if (this.word && now > this.word.began + this.word.long) { this.word = null; wound.next++; wound.at = 0; wound.quiet = now; }
    if (now < this.due) return;
    this.due = Infinity;
    if (!this.word) this.says(now + 0.02, false);
  }

  private runs(now: number): void {
    const { ctx, shelf } = this, cut = shelf.cuts('tape').find((c) => c.what === 'run')!, node = shelf.source(ctx, 'tape'), gain = ctx.createGain();
    node.loop = true; node.loopStart = cut.at + 0.08; node.loopEnd = cut.at + cut.for - 0.08;
    this.spins(node, now); gain.gain.setValueAtTime(0, now); gain.gain.linearRampToValueAtTime(10 ** (HISS / 20), now + COMES);
    node.connect(gain).connect(this.input); node.start(now, node.loopStart);
    this.hiss = { node, gain };
  }

  /** From standing to its own pace. */
  private spins(node: AudioBufferSourceNode, now: number): void { node.playbackRate.setValueAtTime(0.25, now); node.playbackRate.linearRampToValueAtTime(1, now + COMES); }

  private says(at: number, again: boolean): void {
    const { ctx, shelf, wound } = this, what = SAID[wound.next];
    if (!what) return;
    const cut = shelf.cuts('tape').find((c) => c.what === what)!, node = shelf.source(ctx, 'tape'), gain = ctx.createGain(), from = again ? Math.max(0, wound.at - AGAIN) : 0;
    if (again) { this.spins(node, at); gain.gain.setValueAtTime(0, at); gain.gain.linearRampToValueAtTime(1, at + 0.12); }
    node.connect(gain).connect(this.input); release(node, gain); node.start(at, cut.at + from, cut.for - from);
    // While it comes up it covers less of the tape.
    const lost = again ? COMES * (1 - (1 + 0.25) / 2) : 0;
    this.word = { node, gain, began: at + lost - from, long: cut.for };
  }

  /** No current: the reel runs down, and he with it, a third deeper with every syllable that is left. */
  private stands(now: number): void {
    const { word, hiss, wound } = this;
    if (word) { wound.at = Math.min(word.long, Math.max(0.01, now - word.began + FALLS * 0.45)); if (wound.at > word.long - 0.3) { wound.at = 0; wound.next++; } }
    for (const one of [word, hiss]) if (one) {
      const { playbackRate: rate } = one.node;
      rate.cancelScheduledValues(now); rate.setValueAtTime(rate.value, now); rate.linearRampToValueAtTime(0.12, now + FALLS);
      one.gain.gain.cancelScheduledValues(now); one.gain.gain.setValueAtTime(one.gain.gain.value, now); one.gain.gain.linearRampToValueAtTime(0, now + FALLS);
      one.node.stop(now + FALLS + 0.05);
    }
    this.word = this.hiss = null; this.due = Infinity; this.inside = false;
  }

  override cut(now: number): void { super.cut(now); if (this.hiss) this.stands(now); }
  override leave(now: number): void { super.leave(now); if (this.hiss) this.stands(now); }
  override stop(): void { this.word?.node.stop(); this.hiss?.node.stop(); super.stop(); }
}

/** A washer nobody has changed: one drop into an enamel sink, and long enough until the next that one has stopped expecting it. */
export class Tap extends Indoors {
  private drops: Deck<number>;
  private next: number;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 9);
    this.base = -50; this.close = -19; this.wall = [220, 400, 700, 1100]; this.mains = false;
    this.drops = new Deck(shelf.cuts('drip').map((_, i) => i), random);
    this.next = ctx.currentTime + 1 + 5 * random();
  }

  protected run({ now }: Air): void {
    if (now < this.next) return;
    const loud = 0.7 + 0.3 * this.random();
    this.cut1(this.shelf, 'drip', this.drops.draw(), now + 0.02, loud, 0.8 + 0.06 * this.random());
    // The bowl under it answers.
    this.cut1(this.shelf, 'drip', this.drops.draw(), now + 0.075, loud * 0.3, 0.55);
    this.next = now + 7 + 6 * this.random();
  }
}
