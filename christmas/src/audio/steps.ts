import type { Board } from './open';
import { Deck, type Row, type Shelf, clamp, db, release, smooth } from './shelf';
import type { Listener } from './soundscape';

const LEVEL = db(-5.5);
/** Decibels off the treble of every step: the recordings were made with the microphone at the boot, and crunch more than one's own do from up here. */
const SOFT = -6;
/** Metres a second of an ordinary walk. */
const WALK = 1.35;
/** Decibels: the hollow under a tread against the boards themselves. More, and it is a drum. */
const HOLLOW = -14;

/** What lies under the boots, each 0 to 1: powder nobody has trodden, snow the plough and the cars have packed, bare black ice. */
export interface Underfoot { deep: number; packed: number; ice: number }

/** What a foot comes down on. For snow, how it lies there is said by Underfoot. */
export type Surface = 'snow' | 'carpet' | 'wood' | 'lino' | 'tile' | 'concrete';
type Floor = Exclude<Surface, 'snow'>;
/** How each floor takes a boot: decibels, how deep it sounds, how hard, and how long until the foot is off it again. */
const FLOORS: Record<Floor, { loud: number; rate: number; bright: number; until: number; wet: number }> = {
  carpet: { loud: -10, rate: 0.93, bright: -2, until: 0.3, wet: -17 }, wood: { loud: -8, rate: 0.95, bright: 1, until: 0.34, wet: -15 }, lino: { loud: -7, rate: 0.86, bright: 1, until: 0.3, wet: -12 },
  tile: { loud: -5.5, rate: 0.98, bright: 2, until: 0.36, wet: -12 }, concrete: { loud: -6, rate: 0.97, bright: 2, until: 0.34, wet: -11 },
};

/** What a house adds to a step in it: how its floors sound against others, whether its creaking boards are known, and the one just trodden on. */
export interface Tread { loud: number; rate: number; boards: boolean; board: { board: Board; how: number } | null;
  /** A stair, a box of thin boards: 0 the lowest tread, with next to nothing under it, to 1 the highest. */
  hollow?: number;
  /** Metres this foot has come up since the last one, or down if less than nothing. */
  rise?: number }

interface Touch { loud: number; rate: number; bright: number; side: number; from?: number; until?: number; rise?: number;
  /** Hz: only what is under that, and most of it just there: a hollow under boards. */
  boom?: number;
  /** Which of the recorded ones, where it is always the same. */
  which?: number }

/**
 * Boots. On the packed road each step is two real ones laid over each other: the heel going in, then the ball of another step rolling over it.
 * In powder the leg sinks: slower and softer. On ice there is only a knock and a slip.
 * Indoors each floor has its own steps; the first few of them are wet, and for a minute water drips from the coat and the boots.
 */
export class Steps {
  private decks: Record<'deep' | 'packed' | 'quick' | 'scuff' | 'ice' | 'scrape' | 'wet' | 'drip' | 'creak' | Floor, Deck<number>>;
  private fastest = 0;
  private landed = -1;
  private on: Surface = 'snow';
  /** Snow on the boots, and water in the coat, each 0 to 1. */
  private wet = 1;
  private soaked = 1;
  private drop = 0;
  /** The board one stands on, if it is one that talks. */
  private stood: { board: Board; how: number } | null = null;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private random: () => number) {
    const deck = (row: Row) => new Deck(shelf.cuts(row).map((_, i) => i), random);
    this.decks = { deep: deck('deep'), packed: deck('packed'), quick: deck('quick'), scuff: deck('scuff'), ice: deck('ice'), scrape: deck('scrape'), wet: deck('wet'), drip: deck('drip'), creak: deck('creak'), carpet: deck('carpet'), wood: deck('wood'), lino: deck('lino'), tile: deck('tile'), concrete: deck('concrete') };
  }

  private spread(by: number): number { return 1 + (this.random() - 0.5) * 2 * by; }

  private crunch(row: keyof Steps['decks'], when: number, { loud, rate, bright, side, from = 0, until = 9, rise = from ? 0.035 : 0.009, boom, which }: Touch): void {
    const { ctx } = this, cut = this.shelf.cuts(row)[which ?? this.decks[row].draw()];
    const source = this.shelf.source(ctx, row), tone = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    const skip = cut.for * from, length = Math.min((cut.for - skip) / rate, until + 0.1);
    source.playbackRate.value = rate;
    if (boom) { tone.type = 'lowpass'; tone.Q.value = 7; tone.frequency.value = boom; }
    else { tone.type = 'highshelf'; tone.frequency.value = 1900; tone.gain.value = bright + SOFT; }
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

  /** Heel and sole on a floor. */
  private tread(on: Floor, now: number, pace: number, brisk: number, foot: number, side: number, house: Tread | null): void {
    const { random } = this, { loud = 0, rate = 1, rise = 0 } = house ?? {}, f = { ...FLOORS[on], loud: FLOORS[on].loud + loud, rate: FLOORS[on].rate * rate }, hard = on !== 'carpet';
    // A tread up or down is a fifth of a metre. However slowly one goes on stairs, every foot takes the whole of one's weight; going down it falls on it.
    const climbs = clamp(rise / 0.2), falls = clamp(-rise / 0.2, 0, 1.3), effort = climbs + falls > 0.4 || house?.hollow !== undefined ? Math.max(pace, 0.86) : pace;
    this.crunch(on, now, { loud: effort * db(f.loud + 2.5 * brisk + 3.5 * falls - 1.5 * climbs) * this.spread(0.2), rate: foot * f.rate * this.spread(0.05) * (1 + 0.06 * brisk) * (1 - 0.05 * falls), bright: f.bright - SOFT - 4 + 2 * (random() - 0.5) - 1.5 * climbs, side, until: f.until - 0.1 * brisk + 0.05 * climbs, rise: 0.004 + 0.008 * climbs });
    // Down one comes on the ball of the foot, and then the heel. Up, the sole turns on the edge as it pushes off.
    if (falls > 0.4) this.crunch(on, now + 0.085 - 0.02 * brisk + 0.02 * random(), { loud: effort * db(f.loud - 5) * this.spread(0.25), rate: foot * f.rate * 0.9 * this.spread(0.05), bright: f.bright - SOFT - 7, side: side * 1.1, until: 0.2, rise: 0.006 });
    else if (climbs > 0.4 && random() < 0.6) this.crunch(on, now + 0.27 - 0.08 * brisk, { loud: effort * db(f.loud - 13) * this.spread(0.4), rate: foot * f.rate * 1.12, bright: f.bright - SOFT - 3, side: side * 1.1, from: 0.35, until: 0.13, rise: 0.05 });
    if (this.wet > 0.06) this.crunch('wet', now + 0.02 + 0.03 * random(), { loud: effort * db(f.wet) * this.wet ** 0.7 * this.spread(0.3), rate: (hard ? 1.15 : 0.8) * this.spread(0.1), bright: hard ? 2 : -9, side: side * 1.1, until: 0.12 + 0.12 * this.wet, rise: 0.02 });
    // What lies under a tread: a shut box, deeper the further up it is. It answers to every foot, and most to one that comes down on it. Stone has none.
    if (house?.hollow !== undefined && (on === 'wood' || on === 'carpet' || on === 'lino') && this.shelf.has('wood')) {
      const boom = (168 - 46 * house.hollow) * this.spread(0.03);
      this.crunch('wood', now + 0.008, { loud: effort * db(HOLLOW + loud + 3 * falls) * this.spread(0.12), rate: 0.58, bright: 0, boom, which: Math.floor(12 * house.hollow), side: side * 0.7, until: 0.3, rise: 0.008 });
      if (!hard) this.crunch('wood', now + 0.012, { loud: effort * db(f.loud - 5) * this.spread(0.25), rate: foot * 0.66 * this.spread(0.04), bright: -14 - SOFT, side, until: 0.26, rise: 0.012 });
    }
    if (house?.boards || house?.board) this.board(house.board, now + (climbs > 0 ? 0.05 : 0), effort * db(3 * falls), side);
    // Now and then a board under it gives a little.
    else if (on !== 'concrete' && on !== 'tile' && random() < 0.07) this.crunch('creak', now + 0.06, { loud: effort * db(-23) * this.spread(0.4), rate: 0.75 * this.spread(0.12), bright: -5, side, until: 0.35, rise: 0.05 });
    this.wet *= 0.7;
  }

  /** A house whose boards are known: what gives here gave here before, and sighs again as the foot leaves it. */
  private board(to: Tread['board'], now: number, effort: number, side: number): void {
    const left = this.stood, say = ({ board, how }: { board: Board; how: number }, when: number, loud: number, rate: number, from: number) =>
      this.crunch('creak', when, { which: board.voice, loud: effort * db(board.loud + loud) * how * this.spread(0.12), rate: board.rate * rate * this.spread(0.02), bright: -SOFT - 5, side: side * 0.6, from, until: 0.6, rise: 0.03 });
    this.stood = to;
    if (left && left.board !== to?.board) say(left, now + 0.1, -9, 1.16, 0.3);
    if (to) say(to, now + 0.05, left?.board === to.board ? -7 : 0, 1, 0);
  }

  land(step: { x: number; z: number; left: boolean }, under: Underfoot, who: Listener, surface: Surface = 'snow', house: Tread | null = null): void {
    const now = this.ctx.currentTime, { random } = this;
    const pace = who.speed / WALK, brisk = smooth(1.25, 1.8, pace), foot = step.left ? 0.985 : 1.02;
    // First and last steps are only half taken.
    const effort = 0.4 + 0.6 * smooth(0.25, 1, pace) + 0.12 * brisk;
    const side = ((step.x - who.x) * Math.cos(who.yaw) - (step.z - who.z) * Math.sin(who.yaw)) * 1.7;
    this.landed = now;
    this.on = surface === 'snow' || this.shelf.has(surface) ? surface : 'snow';
    if (this.on !== 'snow') { this.tread(this.on, now, effort, brisk, foot, side, house); return; }
    this.stood = null;
    this.wet = Math.min(1, this.wet + 0.4); this.soaked = 1;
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
      return;
    }
    const until = 0.5 - 0.24 * brisk, roll = (0.125 - 0.06 * brisk) * this.spread(0.25);
    this.crunch(random() < brisk * 0.85 ? 'quick' : 'packed', now, { loud: effort * this.spread(0.28), rate: foot * this.spread(0.055) * (1 + 0.05 * brisk), bright: 1.5 * (random() - 0.5) + 2 * brisk, side, until });
    this.crunch(random() < 0.5 * brisk ? 'quick' : 'packed', now + roll, { loud: effort * 0.5 * this.spread(0.35), rate: foot * this.spread(0.08) * 1.05, bright: 1 + 3 * (random() - 0.5), side: side * 1.2, from: 0.12 + random() * 0.18, until: until - roll + 0.04 });
  }

  /** Coming to a stop, the feet are drawn together. */
  update(who: Listener, under: Underfoot): void {
    const now = this.ctx.currentTime, { random } = this;
    if (this.on !== 'snow') this.dry(now);
    this.fastest = Math.max(who.speed, this.fastest * 0.985);
    if (this.fastest > 0.8 && who.speed < 0.4) {
      const hard = clamp(this.fastest / WALK, 0.6, 1.5), when = Math.max(now, this.landed + 0.2) + 0.05, on = this.draw(under), side = (random() - 0.5) * 0.3;
      if (this.on !== 'snow') this.crunch(this.on, when, { loud: 0.4 * hard * db(FLOORS[this.on].loud), rate: 0.9 * this.spread(0.05), bright: -6 - SOFT, side, until: 0.22, rise: 0.02 });
      else if (on === 'ice') this.crunch('scrape', when, { loud: db(-11) * hard, rate: this.spread(0.1), bright: 3, side, until: 0.35, rise: 0.05 });
      else {
        this.crunch('scuff', when, { loud: db(-10) * hard, rate: this.spread(0.1) * 0.95, bright: -7, side, until: 0.4 });
        this.crunch(on, when + 0.2 + random() * 0.1, { loud: 0.34 * hard, rate: 0.94 * this.spread(0.05), bright: -4, side: -side, from: 0.1, until: 0.35 });
      }
      this.fastest = 0;
    }
  }

  /** Standing in the warm: fewer and fewer drops. On carpet they are hardly there. */
  private dry(now: number): void {
    const { random } = this;
    if (this.soaked < 0.04 || !this.shelf.has('drip') || now < this.drop) return;
    if (this.drop > 0) {
      const soft = this.on === 'carpet';
      this.crunch('drip', now + 0.01, { loud: db(soft ? -20 : -13) * (0.4 + 0.6 * random()), rate: (soft ? 0.7 : 1.25) * this.spread(0.2), bright: soft ? -12 : 0, side: 0.5 * (random() - 0.5), rise: 0.003 });
      this.soaked *= 0.94;
    }
    this.drop = now + (0.5 + 1.6 * random()) / (0.25 + 0.75 * this.soaked);
  }
}
