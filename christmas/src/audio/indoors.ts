import { loop } from './outdoors';
import { type Air, type Kind, Place, fall, quirk, type Show, type Source } from './place';
import { Deck, type Row, type Shelf, db, release, smooth } from './shelf';

const AHEAD = 0.3;

/**
 * Behind a wall. From across the lawn only the bottom of a voice comes through; right at the glass it opens a little. The source stands some way into
 * the room, so whoever has their nose to the window is still two to four metres from it.
 */
export abstract class Indoors extends Place {
  protected base = -10;
  protected by = 24;
  /** Hz: what the wall lets through from afar, and how much more the window does close by. */
  protected wall: [number, number, number, number] = [270, 760, 1100, 2200];

  /** How loud it is from a step away in its own room, for what one can get to. */
  protected close = -13;
  /** And how fast it thins out there, decibels for every tenfold. */
  protected thins = 15;

  protected heard({ at, keen, through, home }: Air) {
    const open = smooth(8.5, 2.6, at.d), [near, more, far, rest] = this.wall;
    const out = { loud: db(this.base + fall(at.d, 3, this.by)) * keen * through, near: near + more * open ** 1.4, far: far + rest * open };
    const { more: extra = 0 } = this.source;
    if (extra) out.loud *= db(extra);
    if (!home) return out;
    // Its front door stands open: from the step one hears in, and past it there is no wall left but those between the rooms.
    const { within, ajar, apart } = home, d = home.far ?? at.d, loud = db(extra + this.close + fall(d, 1.2, this.thins) - 4.5 * apart), top = 11000 * 0.42 ** apart * (1 - 0.4 * smooth(2, 9, d));
    const mix = Math.max(within, 0.55 * ajar), up = (a: number, b: number) => a * (b / a) ** mix;
    return { loud: out.loud + (loud - out.loud) * mix, near: up(out.near, top), far: up(out.far, 11000) };
  }

  protected cut1(shelf: Shelf, row: Row, index: number, when: number, loud: number, rate: number, from = 0): number {
    const cut = shelf.cuts(row)[index], source = shelf.source(this.ctx, row), gain = this.ctx.createGain(), skip = cut.for * from;
    source.playbackRate.value = rate;
    // Coming in halfway through a word would click.
    gain.gain.setValueAtTime(from ? 0 : loud, when);
    if (from) gain.gain.linearRampToValueAtTime(loud, when + 0.04);
    source.connect(gain).connect(this.input);
    release(source, gain);
    source.start(when, cut.at + skip, cut.for - skip);
    return (cut.for - skip) / rate;
  }
}

/** A television nobody is watching: people talking in no language, laughter in the right places. Made up as it goes, so it never comes round. */
export class Television extends Indoors {
  private lines: Map<number, Deck<number>>;
  private laughs: Deck<number>;
  private stings: Deck<number>;
  private show: Show;
  private cast: number[];
  private next = 0;
  private turn = 0;
  private until: number;
  private wakes = 0;
  private slow: number;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 17);
    const all = shelf.cuts('talk');
    this.lines = new Map([0, 1, 2, 3].map((who) => [who, new Deck(all.flatMap((c, i) => (c.who === who ? [i] : [])), random)]));
    this.laughs = new Deck(shelf.cuts('laugh').map((_, i) => i), random);
    this.stings = new Deck(shelf.cuts('sting').map((_, i) => i), random);
    this.show = source.show ?? (['comedy', 'film', 'comedy', 'weather'] as const)[Math.floor(quirk(source, 1) * 4)];
    this.cast = this.show === 'weather' ? [3] : this.show === 'film' ? [2, 1] : quirk(source, 2) < 0.5 ? [0, 1] : [1, 3];
    this.until = 2 + Math.floor(random() * 3);
    // A tube takes a second or two to warm.
    this.slow = 1.2 + 1.3 * quirk(source, 3);
    this.base = -12; this.close = -12.5;
    this.wall = [290, 800, 1300, 2400];
    this.rise = 0.05;
  }

  protected override power(up: number, now: number): number {
    if (up < 0.1) { this.wakes = -1; return 0; }
    if (this.wakes < 0) this.wakes = now + this.slow;
    return now < this.wakes ? 0 : 1;
  }

  protected run({ now, up }: Air): void {
    const { random } = this;
    if (up <= 0) { this.next = 0; return; }
    if (this.next > now + AHEAD) return;
    // It was on before anyone listened, so the first thing heard is the rest of a sentence.
    const fresh = this.next === 0, when = Math.max(this.next, now + 0.02);
    const who = this.cast[this.turn % this.cast.length];
    let end = when + this.cut1(this.shelf, 'talk', this.lines.get(who)!.draw(), when, 0.85 + 0.3 * random(), 0.97 + 0.06 * random(), fresh ? 0.25 + 0.3 * random() : 0);
    this.until--;
    if (this.show === 'comedy') {
      if (random() < 0.8) this.turn++;
      end += 0.12 + 0.45 * random();
      if (this.until <= 0) {
        this.until = 2 + Math.floor(random() * 4);
        end += this.cut1(this.shelf, 'laugh', this.laughs.draw(), end - 0.3, 0.62 + 0.3 * random(), 0.96 + 0.08 * random()) - 1.2;
        if (random() < 0.16) end += 0.9 + this.cut1(this.shelf, 'sting', this.stings.draw(), end + 0.7, 0.8, 1);
      }
    } else if (this.show === 'film') {
      if (random() < 0.6) this.turn++;
      end += 0.4 + 3 * random() ** 2;
    } else end += 0.12 + 0.4 * random();
    this.next = end;
  }
}

/** A radio that has been playing old carols since the afternoon: records from before the Great War, one after the other. */
export class Radio extends Indoors {
  private playing: AudioBufferSourceNode | null = null;
  private next = 0;
  private order: number[];
  private offset: number;
  private whole: number;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source) {
    super(ctx, out, source, 62);
    const songs = shelf.cuts('song'), first = Math.floor(quirk(source, 1) * songs.length);
    this.order = songs.map((_, i) => (first + i) % songs.length);
    this.whole = songs.reduce((sum, c) => sum + c.for + Radio.PAUSE, 0);
    this.offset = quirk(source, 2) * songs[first].for * 0.8;
    this.base = -14;
    this.by = 17;
    this.wall = [380, 820, 1500, 2300];
    this.rise = 0.35;
  }

  private static PAUSE = 2.5;

  /** Of all that goes on indoors a tune is what the ear picks out first, so quiet brings it from much further off. */
  protected override heard(air: Air) { const h = super.heard(air); return { ...h, loud: h.loud * air.keen ** 1.6, near: h.near + 130 * (air.keen - 1) }; }

  protected run({ now, up }: Air): void {
    // The station goes on whether anyone can hear it or not.
    if (up <= 0 || now < this.next) return;
    let t = (now + this.offset) % this.whole;
    for (const i of this.order) {
      const cut = this.shelf.cuts('song')[i];
      if (t < cut.for - 1) {
        this.end();
        const source = this.playing = this.shelf.source(this.ctx, 'song'), gain = this.ctx.createGain();
        gain.gain.setValueAtTime(0, now);
        gain.gain.linearRampToValueAtTime(1, now + 0.05);
        source.connect(gain).connect(this.input);
        release(source, gain);
        source.start(now, cut.at + t, cut.for - t);
        this.next = now + cut.for - t + 0.02;
        return;
      }
      if (t < cut.for + Radio.PAUSE) { this.next = now + cut.for + Radio.PAUSE - t; return; }
      t -= cut.for + Radio.PAUSE;
    }
  }

  private end(): void { try { this.playing?.stop(); } catch { /* it had ended already */ } this.playing = null; }
  override stop(): void { this.end(); super.stop(); }
}

/** A clock on a wall. It has a battery: when the street goes dark it is one of the few things that go on. */
export class Clock extends Indoors {
  private ticks: Deck<number>;
  private count = -1;
  /** Against the recording: a small one ticks lighter than a big one. And seconds from tick to tock. */
  protected size = 1;
  protected beat = 1;

  constructor(ctx: BaseAudioContext, protected shelf: Shelf, out: AudioNode, source: Source, protected random: () => number, reach = 9) {
    super(ctx, out, source, reach);
    this.ticks = new Deck(shelf.cuts('clock').map((_, i) => i), random);
    this.mains = false;
    this.base = -8; this.close = -8;
    this.wall = [700, 2100, 2200, 3000];
  }

  protected run({ now }: Air): void {
    const phase = quirk(this.source, 1), count = Math.ceil((now + 0.02 - phase) / this.beat), when = count * this.beat + phase;
    if (count <= this.count || when > now + AHEAD) return;
    this.count = count;
    // Tick, then tock.
    this.cut1(this.shelf, 'clock', this.ticks.draw(), when, (count % 2 ? 0.8 : 1) * (0.92 + 0.16 * this.random()), this.size * (count % 2 ? 0.9 : 1));
  }
}

/** The one on her mantelpiece: a slow, wooden tick in a room where nothing else is said, and every few minutes a single stroke, as if it had to think which hour it is. */
export class Mantel extends Clock {
  private due: number;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, random: () => number) {
    super(ctx, shelf, out, source, random, 11);
    this.size = 0.66;
    // Heard through her window it stands well back in the room.
    this.base = -0.5; this.close = -12;
    this.due = ctx.currentTime + 9 + 25 * random();
  }

  protected override run(air: Air): void {
    super.run(air);
    if (air.now < this.due) return;
    this.due = air.now + 170 + 160 * this.random();
    this.cut1(this.shelf, 'chime', 1, air.now + 0.05, db(-7), 0.445);
  }
}

interface Going { row: Row; reach: number; rate?: number; base: number; close?: number; by?: number; wall: Indoors['wall']; thins?: number; mains?: boolean; rise?: number }

/** 33 turns a minute, once in 1.8 seconds: the recording was cut on a machine that ran a little fast. */
export const TURNING = 0.959;

/** What simply goes on in a room, seen to by nobody. */
const GOING = {
  // The beat comes through the wall long before the tune does.
  party: { row: 'party', reach: 27, base: -19.5, by: 21, wall: [115, 420, 900, 1700], rise: 0.05 },
  // Heard through the wall it was all there was of the house; within it is hardly there.
  runout: { row: 'runout', reach: 9.5, rate: TURNING, base: -11, close: -20, wall: [600, 1900, 1900, 3200], rise: 1.2 },
  // The tin train of the park in half its size.
  railway: { row: 'lap', reach: 10, rate: 1.62, base: -14, wall: [500, 1700, 1700, 3000], rise: 0.5 },
  fire: { row: 'fire', reach: 10, base: -10, wall: [330, 1700, 1500, 3600], mains: false },
  static: { row: 'static', reach: 10, base: -14, wall: [450, 1300, 1600, 3000], rise: 0.05 },
  fridge: { row: 'fridge', reach: 11, base: -32, close: -14, wall: [200, 400, 600, 900], rise: 0.7 },
  monitor: { row: 'monitor', reach: 9, base: -47, close: -29, wall: [300, 600, 900, 900], rise: 0.05 },
  // Taken off the flame a moment ago, or about to be put back.
  kettle: { row: 'kettle', reach: 6, base: -44, close: -19.5, wall: [260, 500, 700, 900], mains: false },
  // The receiver lies beside the telephone, and whoever was at the other end has not hung up either: a hush that is not of this room, and far down in it another room's clock. It lives on the
  // telephone company's own batteries, so in the dark it is still there.
  line: { row: 'line', reach: 2.9, base: -80, close: -15, wall: [300, 300, 900, 900], thins: 34, mains: false },
} satisfies Partial<Record<Kind, Going>>;

export class Goes extends Indoors {
  static has(kind: Kind): kind is keyof typeof GOING { return kind in GOING; }
  protected round: AudioBufferSourceNode;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, kind: keyof typeof GOING) {
    const how: Going = GOING[kind];
    super(ctx, out, source, how.reach);
    this.base = how.base; this.by = how.by ?? 24; this.wall = how.wall; this.close = how.close ?? -13; this.thins = how.thins ?? 15; this.mains = source.wired ?? how.mains ?? true; this.rise = how.rise ?? 0.12;
    this.round = loop(ctx, shelf, how.row, how.rate ?? 1, quirk(source, 4));
    this.round.connect(this.input);
  }

  protected run(_air: Air): void { /* it goes round by itself */ }
  override stop(): void { this.round.stop(); this.round.disconnect(); super.stop(); }
}
