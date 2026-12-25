import { type Air, Place, fall, quirk, type Source } from './place';
import { Deck, Dial, type Shelf, clamp, db, release, smooth } from './shelf';

const AHEAD = 0.3;

/** A row that runs round without a seam; the file holds a little of either side of it. */
export function loop(ctx: BaseAudioContext, shelf: Shelf, row: Parameters<Shelf['cuts']>[0], rate: number, start: number, index = 0): AudioBufferSourceNode {
  const source = shelf.source(ctx, row), cut = shelf.cuts(row)[index], margin = 0.08;
  source.loop = true; source.loopStart = cut.at + margin; source.loopEnd = cut.at + cut.for - margin;
  source.playbackRate.value = rate;
  source.start(0, source.loopStart + start * (source.loopEnd - source.loopStart));
  return source;
}

/** Warm air out of a pipe in the wall, that breathes. After a cut the furnace takes its time before it lights again. */
export class Vent extends Place {
  private air: AudioBufferSourceNode;
  private breath: Dial;
  private gain: GainNode;
  private wakes = 0;
  private wait: number;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, random: () => number) {
    super(ctx, out, source, 24);
    this.gain = ctx.createGain();
    this.air = loop(ctx, shelf, 'vent', 0.9 + 0.25 * quirk(source, 1), random());
    this.air.connect(this.gain).connect(this.input);
    this.breath = new Dial(this.gain.gain, 0.4);
    this.wait = 14 + 26 * quirk(source, 2);
    this.rise = 1.6; this.ends = 0.9;
  }

  /** Its fan runs down, and the note of it. */
  override cut(now: number): void {
    super.cut(now);
    const { playbackRate: r } = this.air, was = r.value;
    r.setValueAtTime(was, now); r.setTargetAtTime(was * 0.3, now, 1.3); r.setValueAtTime(was, now + 9);
  }

  protected override power(up: number, now: number): number {
    if (up < 0.1) { this.wakes = -1; return 0; }
    if (this.wakes < 0) this.wakes = now + this.wait;
    return now < this.wakes ? 0 : 1;
  }

  protected heard({ at, through }: Air) { return { loud: db(-5 + fall(at.d, 1.6, 22)) * through, near: 480 + 2600 * smooth(12, 1.5, at.d), far: 5000 }; }

  protected run({ now }: Air): void {
    const t = now + 60 * quirk(this.source, 3);
    this.breath.set(1 + 0.28 * Math.sin((2 * Math.PI * t) / 6.3) + 0.14 * Math.sin((2 * Math.PI * t) / 2.77 + 1), now);
  }

  override stop(): void { this.air.stop(); this.air.disconnect(); this.gain.disconnect(); super.stop(); }
}

/** Partials of 120 Hz. The iron of a ballast sings the first few; the arc in the lamp gives the rest, thin and dry. */
const IRON = [0, 1, 0.55, 0.2, 0.3, 0.08, 0.12, 0.04, 0.05], ARC = Array.from({ length: 48 }, (_, n) => (n < 5 ? 0 : (n % 2 ? 0.35 : 1) * (n / 5) ** -0.85));

const wave = (ctx: BaseAudioContext, partials: number[]) => ctx.createPeriodicWave(new Float32Array(partials.length), new Float32Array(partials.map((p, i) => (i % 3 ? p : -p))));

/** Anything that hums because the mains does: a sodium lamp on its pole, or the tube in a telephone booth. */
export class Lamp extends Place {
  private iron: OscillatorNode;
  private arc: OscillatorNode;
  private body: GainNode;
  private fizz: GainNode;
  private ring: BiquadFilterNode;
  private bodyDial: Dial;
  private fizzDial: Dial;

  constructor(ctx: BaseAudioContext, out: AudioNode, source: Source, private booth: boolean) {
    super(ctx, out, source, booth ? 9 : 19);
    this.iron = ctx.createOscillator(); this.arc = ctx.createOscillator(); this.body = ctx.createGain(); this.fizz = ctx.createGain(); this.ring = ctx.createBiquadFilter();
    this.iron.setPeriodicWave(wave(ctx, IRON)); this.arc.setPeriodicWave(wave(ctx, ARC));
    this.iron.frequency.value = this.arc.frequency.value = 120;
    // Each has something loose in it that rings along.
    this.ring.type = 'peaking'; this.ring.frequency.value = 240 * (1 + Math.floor(quirk(source, 1) * 5)) + 9; this.ring.Q.value = 3; this.ring.gain.value = 3 + 6 * quirk(source, 2);
    this.body.gain.value = this.fizz.gain.value = 0;
    this.iron.connect(this.body).connect(this.ring); this.arc.connect(this.fizz).connect(this.ring);
    this.ring.connect(this.input);
    this.iron.start(); this.arc.start();
    this.bodyDial = new Dial(this.body.gain, 0.15); this.fizzDial = new Dial(this.fizz.gain, 0.08);
  }

  /** A cold sodium lamp flickers and buzzes long before it gives light. */
  protected override power(up: number): number { return up <= 0.002 ? 0 : this.booth ? smooth(0.2, 0.6, up) : 0.35 + 0.65 * smooth(0.02, 0.5, up); }

  protected heard({ at, keen, through }: Air) {
    // The poles are over seven metres high: right under one is as near as it gets.
    return this.booth ? { loud: db(-31 + fall(at.d, 1, 21)) * through, near: 900 + 3500 * smooth(6, 1.2, at.d), far: 6000 }
      : { loud: db(-38 + fall(at.d, 6, 26)) * keen * through, near: 500 + 3200 * smooth(15, 6, at.d), far: 5500 };
  }

  protected run({ now, up }: Air): void {
    const t = now + 100 * quirk(this.source, 3), waver = 0.5 + 0.28 * Math.sin(t * 1.7) + 0.22 * Math.sin(t * 4.3 + 2), cold = 1 - up;
    this.bodyDial.set(this.booth ? 0.25 : 1 - 0.5 * cold, now);
    this.fizzDial.set((this.booth ? 0.5 : 0.22 + 0.5 * cold) * (0.75 + (0.35 + 0.6 * cold) * waver), now);
  }

  override cut(now: number): void {
    super.cut(now);
    // The voltage sags before it goes, and the note with it.
    for (const o of [this.iron, this.arc]) { o.detune.setValueAtTime(0, now); o.detune.linearRampToValueAtTime(-320, now + 0.24); o.detune.setValueAtTime(0, now + 1); }
  }

  override stop(): void { for (const o of [this.iron, this.arc]) { o.stop(); o.disconnect(); } for (const n of [this.body, this.fizz, this.ring]) n.disconnect(); super.stop(); }
}

/** Seconds it takes there and back: SWING in world/moving.ts. */
const SWINGS = 2.75;

/** One swing, still going a little, though there is no wind and nobody has been here. */
export class Swing extends Place {
  private there: Deck<number>;
  private back: Deck<number>;
  private next = 0;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 52);
    const cuts = shelf.cuts('swing').map((c, i) => [c.back, i] as const);
    this.there = new Deck(cuts.filter((c) => !c[0]).map((c) => c[1]), random);
    this.back = new Deck(cuts.filter((c) => c[0]).map((c) => c[1]), random);
    this.mains = false;
  }

  protected heard({ at, keen, through }: Air) { return { loud: db(-9 + fall(at.d, 3, 19)) * (0.5 + 0.5 * keen) * through, near: 1300 + 5200 * smooth(38, 3, at.d), far: 7000 }; }

  private creak(index: number, when: number, loud: number, rate: number): void {
    const cut = this.shelf.cuts('swing')[index], source = this.shelf.source(this.ctx, 'swing'), gain = this.ctx.createGain();
    source.playbackRate.value = rate; gain.gain.value = loud;
    source.connect(gain).connect(this.input);
    release(source, gain);
    source.start(when, cut.at, cut.for);
  }

  protected run({ now }: Air): void {
    const { random } = this;
    if (this.next === 0) this.next = now + 0.4 + 3 * random();
    if (this.next > now + AHEAD) return;
    const when = Math.max(this.next, now + 0.02);
    if (random() < 0.75) this.creak(this.there.draw(), when, 0.65 + 0.4 * random(), 0.8 + 0.05 * random());
    if (random() < 0.45) this.creak(this.back.draw(), when + SWINGS / 2 + 0.06 * random(), 0.3 + 0.2 * random(), 0.86 + 0.05 * random());
    this.next = when + SWINGS + 0.05 * (random() - 0.5);
  }
}

/** A storm door, a loose step, a board of the hut: they give when the wind leans on them, and otherwise never. */
export class Hinge extends Place {
  private ones: Deck<number>;
  private next: number;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 13);
    this.ones = new Deck(shelf.cuts('creak').map((_, i) => i), random);
    this.next = ctx.currentTime + 2 + 9 * random();
    this.mains = false;
  }

  protected heard({ at, through }: Air) { return { loud: db(-13 + fall(at.d, 2, 22)) * through, near: 700 + 2600 * smooth(11, 1.5, at.d), far: 5000 }; }

  protected run({ now, gust }: Air): void {
    const { random, shelf, ctx } = this;
    if (now < this.next || gust < 1.12) return;
    this.next = now + 9 + 26 * random();
    const cut = shelf.cuts('creak')[this.ones.draw()], source = shelf.source(ctx, 'creak'), gain = ctx.createGain();
    source.playbackRate.value = 0.62 + 0.12 * quirk(this.source, 1) + 0.08 * random(); gain.gain.value = 0.5 + 0.5 * random();
    source.connect(gain).connect(this.input);
    release(source, gain);
    source.start(now + 0.03, cut.at, cut.for);
  }
}

/** The little tree in the middle of the woods, lit by nobody. Two of its glass balls touch when the air moves; a flake comes down on a bulb that is warm. From five steps off there is nothing. */
export class Spruce extends Place {
  private balls: Deck<number>;
  private flakes: Deck<number>;
  private touch: number;
  private tick: number;

  constructor(ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, source: Source, private random: () => number) {
    super(ctx, out, source, 6);
    const which = (what: string) => shelf.cuts('glass').flatMap((c, i) => (c.what === what ? [i] : []));
    this.balls = new Deck(which('ball'), random); this.flakes = new Deck(which('tick'), random);
    this.touch = ctx.currentTime + 1.5 + 4 * random(); this.tick = ctx.currentTime + 0.5 + 2 * random();
    this.mains = false;
  }

  /** No trees are between: one stands in its clearing. */
  protected heard({ at }: Air) { return { loud: db(-9 + fall(at.d, 1, 23)), near: 2600 + 7000 * smooth(5, 1, at.d), far: 9000 }; }

  private say(index: number, now: number, loud: number, rate: number): void {
    const cut = this.shelf.cuts('glass')[index], source = this.shelf.source(this.ctx, 'glass'), gain = this.ctx.createGain(), pan = this.ctx.createStereoPanner();
    source.playbackRate.value = rate; gain.gain.value = loud;
    // It is as wide as one's arms, and one stands before it.
    pan.pan.value = 0.9 * (this.random() - 0.5);
    source.connect(gain).connect(pan).connect(this.input);
    release(source, gain, pan);
    source.start(now + 0.03, cut.at, cut.for);
  }

  protected run({ now, gust }: Air): void {
    const { random } = this;
    if (now >= this.touch) {
      this.say(this.balls.draw(), now, 0.25 + 0.75 * random() ** 1.5, 0.93 + 0.14 * random());
      // In still air hardly ever.
      this.touch = now + (3 + 11 * random() ** 1.4) / clamp(gust, 0.4, 1.6);
    }
    if (now >= this.tick) { this.say(this.flakes.draw(), now, 0.3 + 0.7 * random() ** 2, 0.85 + 0.3 * random()); this.tick = now + 0.7 + 5.5 * random() ** 1.5; }
  }
}

/** Metres from the middle of the toy train's circle to its track, and seconds it takes to go round. */
const TRACK = 1.5, LAP = 28;

/** The toy train under the great tree: tin wheels over twelve joints. It is heard where it is on its circle. */
export class ToyTrain extends Place {
  private tin: AudioBufferSourceNode;
  private rate: Dial;
  private turned = 0;
  private last = NaN;
  private speed = 1;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, random: () => number) {
    super(ctx, out, source, 34);
    this.tin = loop(ctx, shelf, 'lap', 1, random());
    this.tin.connect(this.input);
    this.rate = new Dial(this.tin.playbackRate, 0.5);
    this.rise = 0.3; this.ends = 0.4;
  }

  protected heard({ at, through }: Air) {
    // Round the circle, seen from the ears: to the side it shifts, behind the tree it dulls.
    const turn = (2 * Math.PI * this.turned) / LAP, nearer = Math.cos(turn) * TRACK, d = Math.max(0.8, at.d - nearer), hidden = smooth(0.2, -0.9, Math.cos(turn)) * smooth(12, 3, at.d);
    return { loud: db(-11.5 + fall(d, 2, 21) - 3 * hidden) * through, near: (1200 + 5200 * smooth(22, 2, d)) * (1 - 0.45 * hidden), far: 7500 };
  }

  override update(air: Air): void {
    const side = Math.sin((2 * Math.PI * this.turned) / LAP) * TRACK, { at } = air;
    super.update({ ...air, at: { ...at, right: clamp((at.right * at.flat + side) / Math.max(1, Math.hypot(at.flat, side)), -1, 1) } });
  }

  protected run({ now, up }: Air): void {
    this.speed = up > 0.5 ? 1 : 0.3;
    this.turned += Number.isNaN(this.last) ? 0 : (now - this.last) * this.speed;
    this.last = now;
    this.rate.set(this.speed, now);
  }

  override stop(): void { this.tin.stop(); this.tin.disconnect(); super.stop(); }
}

/** Partials of one small gong, against its note, and how soon each is gone. */
const GONG = [[1, 1, 0.5], [2.41, 0.5, 0.28], [3.9, 0.28, 0.16], [5.7, 0.12, 0.09]];

/**
 * A telephone in its booth. The tube hums with the street, but the bell hangs on the telephone company's own wire: every few minutes, when they test
 * the line, it says a single small "ting". Never more: nobody is calling.
 */
export class Payphone extends Lamp {
  private bell: GainNode;
  private direct: BiquadFilterNode;
  private due: number;
  private lit = 1;

  /** `engaged` while somebody rings it, or is about to: nobody tests the line then. */
  constructor(ctx: BaseAudioContext, world: AudioNode, source: Source, private random: () => number, private engaged: () => boolean = () => false) {
    super(ctx, world, source, true);
    this.bell = ctx.createGain(); this.direct = ctx.createBiquadFilter();
    this.direct.type = 'lowpass';
    this.bell.connect(this.direct).connect(world);
    this.due = ctx.currentTime + 70 + 160 * random();
  }

  protected override run(air: Air): void {
    super.run(air);
    const { now, at, up } = air, { random } = this;
    // The dark is when it is noticed.
    if (up < 0.1 && this.lit >= 0.1) this.due = now + 8.5 + 3 * random();
    this.lit = up;
    if (now < this.due) return;
    this.due = now + 150 + 200 * random();
    if (this.engaged()) return;
    this.bell.gain.value = db(-32 + fall(at.d, 2, 19)) * smooth(60, 35, at.d);
    this.direct.frequency.value = 1800 + 6000 * smooth(30, 2, at.d);
    this.ting(now + 0.05, 1370, 1); this.ting(now + 0.115, 1615, 0.6);
  }

  private ting(when: number, note: number, loud: number): void {
    for (const [ratio, much, seconds] of GONG) {
      const o = this.ctx.createOscillator(), g = this.ctx.createGain();
      o.frequency.value = note * ratio;
      g.gain.setValueAtTime(0, when);
      g.gain.linearRampToValueAtTime(much * loud, when + 0.002);
      g.gain.setTargetAtTime(0, when + 0.002, seconds / 2.2);
      o.connect(g).connect(this.bell);
      release(o, g);
      o.start(when); o.stop(when + seconds * 4);
    }
  }

  override stop(): void { super.stop(); this.bell.disconnect(); this.direct.disconnect(); }
}
