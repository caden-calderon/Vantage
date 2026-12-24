import { Deck, type Row, type Shelf, clamp, db, release, smooth } from './shelf';
import type { Listener } from './soundscape';

const LEVEL = db(-5.5);
/** Decibels off the treble of every step: the recordings were made with the microphone at the boot, and crunch more than one's own do from up here. */
const SOFT = -6;
/** Metres a second of an ordinary walk. */
const WALK = 1.35;

/** What lies under the boots, each 0 to 1: powder nobody has trodden, snow the plough and the cars have packed, bare black ice. */
export interface Underfoot { deep: number; packed: number; ice: number }

interface Touch { loud: number; rate: number; bright: number; side: number; from?: number; until?: number; rise?: number;
  /** Hz and Q of a narrow voice in it: snow that squeaks. */
  squeak?: number }

/**
 * Boots. On the packed road each step is two real ones laid over each other: the heel going in, then the ball of another step rolling over it.
 * In powder the leg sinks: slower, softer, and at the very end the snow under the sole is pressed so hard that it squeaks. On ice there is only a knock and a slip.
 */
export class Steps {
  private decks: Record<'deep' | 'packed' | 'quick' | 'scuff' | 'ice' | 'scrape', Deck<number>>;
  private fastest = 0;
  private landed = -1;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private random: () => number) {
    const deck = (row: Row) => new Deck(shelf.cuts(row).map((_, i) => i), random);
    this.decks = { deep: deck('deep'), packed: deck('packed'), quick: deck('quick'), scuff: deck('scuff'), ice: deck('ice'), scrape: deck('scrape') };
  }

  private spread(by: number): number { return 1 + (this.random() - 0.5) * 2 * by; }

  private crunch(row: keyof Steps['decks'], when: number, { loud, rate, bright, side, from = 0, until = 9, rise = from ? 0.035 : 0.009, squeak }: Touch): void {
    const { ctx } = this, cut = this.shelf.cuts(row)[this.decks[row].draw()];
    const source = this.shelf.source(ctx, row), tone = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    const skip = cut.for * from, length = Math.min((cut.for - skip) / rate, until + 0.1);
    source.playbackRate.value = rate;
    if (squeak) {
      tone.type = 'bandpass'; tone.Q.value = 8;
      tone.frequency.setValueAtTime(squeak * 0.82, when); tone.frequency.linearRampToValueAtTime(squeak * 1.12, when + Math.min(length, 0.2));
    } else { tone.type = 'highshelf'; tone.frequency.value = 1900; tone.gain.value = bright + SOFT; }
    gain.gain.setValueAtTime(0, when);
    gain.gain.linearRampToValueAtTime(loud * LEVEL, when + rise);
    // Lifted off before the next one lands, so each step keeps its own shape.
    if (until < length) gain.gain.setTargetAtTime(0, when + until * 0.72, until * 0.13);
    pan.pan.value = clamp(side, -0.6, 0.6);
    source.connect(tone).connect(gain).connect(pan).connect(this.out);
    release(source, tone, gain, pan);
    source.start(when, cut.at + skip, length * rate);
  }

  /** One of the three grounds, more often the more of it there is. */
  private draw({ deep, packed, ice }: Underfoot): 'deep' | 'packed' | 'ice' {
    const d = clamp(deep), i = clamp(ice), p = clamp(packed) + (d + i > 0 ? 0 : 1);
    let at = this.random() * (d + p + i);
    if ((at -= i) < 0) return 'ice';
    return at - d < 0 ? 'deep' : 'packed';
  }

  land(step: { x: number; z: number; left: boolean }, under: Underfoot, who: Listener): void {
    const now = this.ctx.currentTime, { random } = this;
    const pace = who.speed / WALK, brisk = smooth(1.25, 1.8, pace), foot = step.left ? 0.985 : 1.02;
    // First and last steps are only half taken.
    const effort = 0.4 + 0.6 * smooth(0.25, 1, pace) + 0.12 * brisk;
    const side = ((step.x - who.x) * Math.cos(who.yaw) - (step.z - who.z) * Math.sin(who.yaw)) * 1.7;
    this.landed = now;
    const on = this.draw(under);
    if (on === 'ice') {
      this.crunch('ice', now, { loud: effort * db(-1.5) * this.spread(0.3), rate: foot * 1.22 * this.spread(0.07), bright: 4 + 2 * random(), side, until: 0.15, rise: 0.003 });
      const slips = random() < 0.14;
      this.crunch('scrape', now + 0.05 + 0.03 * random(), { loud: effort * db(slips ? -8 : -12.5) * this.spread(0.3), rate: 1.12 * this.spread(0.08), bright: 5, side: side * 1.2, from: 0.15, until: slips ? 0.42 : 0.17 + 0.08 * random(), rise: 0.03 });
      return;
    }
    if (on === 'deep') {
      const slow = 0.8 - 0.1 * clamp(under.deep) + 0.12 * brisk, until = 0.6 - 0.26 * brisk;
      this.crunch('deep', now, { loud: effort * db(-3) * this.spread(0.22), rate: foot * slow * this.spread(0.05), bright: -4.5 + 1.5 * random(), side, until, rise: 0.028 });
      this.crunch('deep', now + 0.17 - 0.07 * brisk, { loud: effort * 0.3 * this.spread(0.3), rate: foot * (slow + 0.12) * this.spread(0.07), bright: -3, side: side * 1.2, from: 0.15 + 0.15 * random(), until: until - 0.14, rise: 0.05 });
      // The last centimetre.
      if (random() < 0.8) this.crunch('packed', now + 0.27 - 0.1 * brisk + 0.05 * random(), { loud: effort * db(7) * this.spread(0.4), rate: 1.05 * this.spread(0.1), bright: 0, side: side * 1.1, from: 0.12, until: 0.13 + 0.07 * random(), rise: 0.03, squeak: 1250 * this.spread(0.16) });
      return;
    }
    const until = 0.5 - 0.24 * brisk, roll = (0.125 - 0.06 * brisk) * this.spread(0.25);
    this.crunch(random() < brisk * 0.85 ? 'quick' : 'packed', now, { loud: effort * this.spread(0.28), rate: foot * this.spread(0.055) * (1 + 0.05 * brisk), bright: 1.5 * (random() - 0.5) + 2 * brisk, side, until });
    this.crunch(random() < 0.5 * brisk ? 'quick' : 'packed', now + roll, { loud: effort * 0.5 * this.spread(0.35), rate: foot * this.spread(0.08) * 1.05, bright: 1 + 3 * (random() - 0.5), side: side * 1.2, from: 0.12 + random() * 0.18, until: until - roll + 0.04 });
  }

  /** Coming to a stop, the feet are drawn together. */
  update(who: Listener, under: Underfoot): void {
    const now = this.ctx.currentTime, { random } = this;
    this.fastest = Math.max(who.speed, this.fastest * 0.985);
    if (this.fastest > 0.8 && who.speed < 0.4) {
      const hard = clamp(this.fastest / WALK, 0.6, 1.5), when = Math.max(now, this.landed + 0.2) + 0.05, on = this.draw(under), side = (random() - 0.5) * 0.3;
      if (on === 'ice') this.crunch('scrape', when, { loud: db(-11) * hard, rate: this.spread(0.1), bright: 3, side, until: 0.35, rise: 0.05 });
      else {
        this.crunch('scuff', when, { loud: db(-10) * hard, rate: this.spread(0.1) * 0.95, bright: -7, side, until: 0.4 });
        this.crunch(on, when + 0.2 + random() * 0.1, { loud: 0.34 * hard, rate: 0.94 * this.spread(0.05), bright: -4, side: -side, from: 0.1, until: 0.35 });
      }
      this.fastest = 0;
    }
  }
}
