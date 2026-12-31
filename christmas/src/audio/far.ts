import { toward } from './place';
import { type Deck, Dial, type Shelf, clamp, db, release, smooth } from './shelf';
import type { Listener } from './soundscape';

/** Where the railway crosses the road, miles off, counted as yaw is. */
const CROSSING = -1.9;
/** Seconds between the beginnings of long, long, short, long, as they are blown at every crossing. */
const CALL = [0, 4.7, 7.9, 9.9];
/** Seconds the wheels are heard before the first blast, if one listens for them, and how long the whole train takes to be gone again. */
const COMING = 8, PASSING = 74;

/**
 * A freight train far out in the snow, once in several minutes: the whole call or one long blast, and then once or twice more from further down the line, each fainter than the last. Under it,
 * on the edge of hearing, goes the train itself. It waits while the street is dark: that silence is its own.
 */
export class Horn {
  private due: number;
  private pan: StereoPannerNode;
  private side: Dial;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, private random: () => number) {
    // The first blast falls between one and two minutes after arriving.
    this.due = ctx.currentTime + 60 - COMING + 58 * random();
    this.pan = ctx.createStereoPanner();
    this.pan.connect(out);
    this.side = new Dial(this.pan.pan, 0.15);
  }

  update(who: Listener, dark: boolean, now: number): void {
    this.side.set(clamp(0.6 * toward(CROSSING, who), -0.6, 0.6), now);
    if (dark) { this.due = Math.max(this.due, now + 40); return; }
    if (now < this.due) return;
    this.due = now + 250 + 230 * this.random();
    this.pass(now + 0.1);
  }

  /** Nothing of it before that moment. */
  wait(until: number): void { this.due = Math.max(this.due, until); }

  /** One train, from the first of its wheels to the last. */
  pass(from: number): void {
    const { ctx, shelf, random } = this, far = ctx.createBiquadFilter(), low = ctx.createBiquadFilter(), sum = ctx.createGain(), when = from + COMING;
    far.type = 'lowpass'; far.Q.value = 0.4;
    low.type = 'highpass'; low.frequency.value = 230;
    sum.gain.value = db(-11.8);
    far.connect(low).connect(sum).connect(this.pan);
    const cuts = shelf.cuts('horn'), rate = 0.9 + 0.05 * random(), whole = random() < 0.75;
    const calls: [at: number, index: number, loud: number, slow: number][] = whole ? CALL.map((at, i) => [at, i + 1, 1 - 0.1 * i, 1]) : [[0, 0, 0.85, 1]];
    // The next road down the line, and the one after that.
    let at = whole ? 13.5 : 7.5;
    for (let more = whole && random() < 0.45 ? 2 : 1, i = 0; i < more; i++) { at += 4.5 + 4 * random(); calls.push([at, i ? 4 : 1, db(-5.5 - 5 * i), 0.985 - 0.01 * i]); at += 5.5; }
    // What is further off is duller.
    far.frequency.setValueAtTime(680, when); far.frequency.linearRampToValueAtTime(650, when + 11); far.frequency.linearRampToValueAtTime(360, when + at + 2);
    let last: AudioBufferSourceNode | null = null;
    for (const [t, i, loud, slow] of calls) {
      const source = shelf.source(ctx, 'horn'), gain = ctx.createGain();
      source.playbackRate.value = rate * slow;
      // The air between is never the same from one second to the next.
      gain.gain.setValueAtTime(loud, when + t);
      for (let k = 1; k < 6; k++) gain.gain.linearRampToValueAtTime(loud * (0.62 + 0.5 * random()), when + t + k * 1.1);
      source.connect(gain).connect(far);
      release(source, gain);
      source.start(when + t, cuts[i].at, cuts[i].for);
      last = source;
    }
    last!.addEventListener('ended', () => { for (const n of [far, low, sum]) n.disconnect(); });
    if (shelf.has('rumble')) this.wheels(from);
  }

  /** A hundred wagons over the same joints, miles away: more in the ground than in the air. */
  private wheels(from: number): void {
    const { ctx, shelf, random } = this, source = shelf.source(ctx, 'rumble'), [cut] = shelf.cuts('rumble'), dull = ctx.createBiquadFilter(), swell = ctx.createGain(), n = 64, curve = new Float32Array(n);
    let lean = 1;
    for (let i = 0; i < n; i++) {
      const t = i / (n - 1);
      lean += (0.75 + 0.5 * random() - lean) * 0.4;
      curve[i] = db(-18) * smooth(0, 0.24, t) * smooth(1, 0.42, t) * lean;
    }
    curve[0] = curve[n - 1] = 0;
    source.loop = true; source.loopStart = cut.at + 0.08; source.loopEnd = cut.at + cut.for - 0.08; source.playbackRate.value = 0.92;
    dull.type = 'lowpass'; dull.Q.value = 0.4;
    dull.frequency.setValueAtTime(110, from); dull.frequency.linearRampToValueAtTime(190, from + PASSING * 0.3); dull.frequency.linearRampToValueAtTime(90, from + PASSING);
    swell.gain.setValueAtTime(0, 0); swell.gain.setValueCurveAtTime(curve, from, PASSING);
    source.connect(dull).connect(swell).connect(this.pan);
    release(source, dull, swell);
    source.start(from, cut.at + 0.1 + 20 * random()); source.stop(from + PASSING);
  }

  stop(): void { this.pan.disconnect(); }
}

/** Where the next town is, counted as yaw is; seconds from stroke to stroke of its clock; how much bigger the bell is than the recorded one; and how loud from here, decibels. */
const TOWN = 0.65, STROKE = 3.8, GREAT = 0.84, FROM_HERE = -17;

/** Midnight, from the next town: twelve strokes of one old bell, miles off through the snow. More of it is felt than heard, a hum and a minor third that hang over the woods; the air between is never the same from one stroke to the next. */
export class Midnight {
  private pan: StereoPannerNode;
  private side: Dial;
  private all: GainNode;
  private much: Dial;
  private sources: AudioBufferSourceNode[] = [];
  /** When the last stroke has been struck, and when it has rung out. */
  readonly struck: number;
  private over: number;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, private from = TOWN, random: () => number) {
    this.pan = ctx.createStereoPanner(); this.all = ctx.createGain();
    this.all.connect(this.pan).connect(out);
    this.side = new Dial(this.pan.pan, 0.15); this.much = new Dial(this.all.gain, 0.8);
    const [cut] = shelf.cuts('toll'), begun = ctx.currentTime + 0.1, long = cut.for / GREAT;
    let air = 0.5;
    for (let i = 0; i < 12; i++) {
      // The clock is sure of its time; the clapper is not quite, and the wind carries one stroke further than the next.
      const at = begun + i * STROKE + 0.05 * random(), source = shelf.source(ctx, 'toll'), dull = ctx.createBiquadFilter(), gain = ctx.createGain(), loud = db(FROM_HERE + (i === 11 ? 0.5 : 0));
      air += (random() - air) * 0.7;
      dull.type = 'lowpass'; dull.Q.value = 0.4; dull.frequency.value = 330 + 260 * air;
      gain.gain.setValueAtTime(loud * (0.72 + 0.36 * air), at);
      for (let k = 1; k < 8; k++) gain.gain.linearRampToValueAtTime(loud * (0.72 + 0.36 * air) * (0.82 + 0.34 * random()), at + (k * long) / 8);
      source.playbackRate.value = GREAT;
      source.connect(dull).connect(gain).connect(this.all);
      release(source, dull, gain);
      source.start(at, cut.at, cut.for);
      this.sources.push(source);
    }
    this.struck = begun + 11 * STROKE; this.over = this.struck + long + 0.5;
  }

  /** False once nothing is left of it. `cover` 1 deep among the trees, which take a part of it. */
  update(who: Listener, cover: number, now: number): boolean {
    this.side.set(clamp(0.6 * toward(this.from, who), -0.6, 0.6), now); this.much.set(db(-4 * cover), now);
    return now < this.over;
  }

  stop(): void { for (const s of this.sources) { s.onended = null; s.disconnect(); } this.all.disconnect(); this.pan.disconnect(); }
}

/** Metres over the ground from whoever stands below to where it is nearest, how high it flies, and how far off it begins: as world/omen.ts has it. */
const AWAY = 78, HIGH = 104, BEGINS = 264;
/** Metres a second that sound goes in such cold. */
const SOUND = 326;
/** Hz: what so much snow in the air leaves of a voice from there, of the walls' answer, and of the woods'. A hundred metres take the edge off a voice and no more: the words arrive. */
const VOICE = 2100, WALLS = 760, WOODS = 560;

/** Decibels: a big man who calls up there with all his chest is heard down here, over snow that swallows everything else; and by how much softer the walls and the woods say it after him. */
const CALL_LEVEL = -10.5, FROM_WALLS = -13, FROM_WOODS = -10;

type Flat = readonly [x: number, z: number];

/**
 * Something passing very high up: harness bells, so thin that the snow might be making them, and as they go one soft note. Where it is nearest somebody up there laughs, out of a deep chest and in no hurry;
 * the houses say it after him, and at last the woods. Mostly he does it once more, otherwise and from much further off, and never as he did the last time he came.
 * It is heard from where it flies, whichever way one turns one's head meanwhile.
 */
export class Flight {
  private pan: StereoPannerNode;
  private side: Dial;
  private bells: { source: AudioBufferSourceNode; rate: number; dial: Dial }[] = [];
  private begun: number;
  private long: number;
  /** Where it comes from, is nearest, and goes to. */
  private way: [Flat, Flat, Flat];
  private was: Flat;
  private calls: { at: number; which: number; loud: number; dull: number }[] = [];
  /** What is being called just now: its pitch goes with the flight. */
  private voices: { rate: number; dial: Dial; until: number }[] = [];

  /** `from` is where it comes from, counted as yaw is, or a place. */
  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, who: Listener, from: number | { x: number; z: number }, seconds: number, private tile: readonly [number, number], private random: () => number, laughs: Deck<number>) {
    const now = this.begun = ctx.currentTime + 0.05, long = this.long = Math.max(4, seconds);
    const direction = typeof from === 'number' ? from : Math.atan2(-(from.x - who.x), -(from.z - who.z)), off = typeof from === 'number' ? BEGINS : Math.hypot(from.x - who.x, from.z - who.z);
    // It is nearest straight ahead of whoever looks that way as it comes; or, if they look elsewhere, somewhere to that side.
    const turned = Math.atan2(Math.sin(who.yaw - direction), Math.cos(who.yaw - direction)), ahead = Math.abs(turned) > 0.7 && Math.abs(turned) < 1.9 ? who.yaw : direction + (turned < 0 ? -1.27 : 1.27);
    const put = (d: number, yaw: number): Flat => [who.x - Math.sin(yaw) * d, who.z - Math.cos(yaw) * d];
    this.way = [put(off, direction), put(AWAY, ahead), put(off, 2 * ahead - direction)];
    this.was = [who.x, who.z];
    this.pan = ctx.createStereoPanner(); this.pan.connect(out);
    this.side = new Dial(this.pan.pan, 0.2);
    this.harness(now, long);
    // He begins a little before it is nearest, so that he is overhead while he laughs.
    this.calls.push({ at: long * (0.43 + 0.04 * random()), which: laughs.draw(), loud: db(-1 + 2 * random()), dull: 1 });
    if (random() < 0.7) this.calls.push({ at: long * (0.74 + 0.05 * random()), which: laughs.draw(), loud: db(-4.5), dull: 0.6 });
    this.update(who, ctx.currentTime);
  }

  /** Where it is at a moment, as seen from the ears: how far, and how far to the right, -1 to 1, less the higher over them it stands. */
  private seen(who: Listener, at: number): { d: number; right: number } {
    const u = 2 * clamp((at - this.begun) / this.long) - 1, [a, b, c] = this.way, on = (k: 0 | 1) => b[k] + (u * (c[k] - a[k])) / 2 + u * u * ((c[k] + a[k]) / 2 - b[k]);
    const dx = on(0) - who.x, dz = on(1) - who.z, d = Math.hypot(dx, dz, HIGH);
    return { d, right: (dx * Math.cos(who.yaw) - dz * Math.sin(who.yaw)) / d };
  }

  /** Whether there is still something of it in the air. */
  heard(now: number): boolean { return now < this.begun + 0.95 * this.long; }

  /** False once it is over. */
  update(who: Listener, now: number): boolean {
    // Whoever walks out of the world on one side comes in on the other; what flies over them comes along.
    const jump = [Math.round((who.x - this.was[0]) / this.tile[0]) * this.tile[0], Math.round((who.z - this.was[1]) / this.tile[1]) * this.tile[1]];
    if (jump[0] || jump[1]) this.way = this.way.map(([x, z]) => [x + jump[0], z + jump[1]] as const) as unknown as [Flat, Flat, Flat];
    this.was = [who.x, who.z];
    const { d, right } = this.seen(who, now), nears = d - this.seen(who, now + 0.5).d;
    this.side.set(clamp(0.72 * right, -0.6, 0.6), now);
    // Coming, everything is a little higher than going.
    const bend = 1 + (nears / 0.5) / SOUND;
    this.voices = this.voices.filter((v) => now < v.until);
    for (const b of [...this.bells, ...this.voices]) b.dial.set(b.rate * bend, now);
    while (this.calls.length && this.begun + this.calls[0].at + d / SOUND < now + 0.25) {
      const c = this.calls.shift()!;
      if (this.shelf.has('call')) this.call(Math.max(now + 0.02, this.begun + c.at + d / SOUND), c, bend, clamp(0.72 * right, -0.6, 0.6));
    }
    return now < this.begun + this.long + 8;
  }

  private call(when: number, { which, loud, dull }: { which: number; loud: number; dull: number }, bend: number, side: number): void {
    const { ctx, shelf, random } = this, cuts = shelf.cuts('call'), own = 0.98 + 0.04 * random();
    const play = (index: number, at: number, much: number, tone: number, to: AudioNode | number) => {
      const source = shelf.source(ctx, 'call'), low = ctx.createBiquadFilter(), gain = ctx.createGain(), place = typeof to === 'number' ? ctx.createStereoPanner() : null, long = cuts[index].for / own;
      source.playbackRate.value = own * bend; low.type = 'lowpass'; low.Q.value = 0.4; low.frequency.value = tone * dull;
      // So much moving air between him and here carries now more of it, now less.
      gain.gain.setValueAtTime(much * loud, at);
      for (let k = 1; k <= 6; k++) gain.gain.linearRampToValueAtTime(much * loud * (0.86 + 0.24 * random()), at + (k * long) / 6);
      source.connect(low).connect(gain);
      if (place) { place.pan.value = to as number; gain.connect(place).connect(this.out); } else gain.connect(to as AudioNode);
      release(source, low, gain, ...(place ? [place] : []));
      source.start(at, cuts[index].at, cuts[index].for);
      this.voices.push({ rate: own, dial: new Dial(source.playbackRate, 0.3), until: at + long * 1.1 });
    };
    play(which, when, db(CALL_LEVEL), VOICE, this.pan);
    // The fronts across the road, then everything behind them.
    play(which, when + 0.37 + 0.05 * random(), db(CALL_LEVEL + FROM_WALLS), WALLS, clamp(-0.5 * side + 0.3 * (random() - 0.5), -0.6, 0.6));
    play(which + cuts.findIndex((c) => c.what === 'late'), when + 0.85 + 0.1 * random(), db(CALL_LEVEL + FROM_WOODS), WOODS, clamp(0.4 * side + 0.8 * (random() - 0.5), -0.6, 0.6));
  }

  private harness(now: number, long: number): void {
    const { ctx, shelf, random } = this, high = ctx.createBiquadFilter(), soft = ctx.createBiquadFilter(), trot = ctx.createGain(), swell = ctx.createGain();
    high.type = 'highpass'; high.frequency.value = 2300; soft.type = 'lowpass'; soft.frequency.value = 6800; soft.Q.value = 0.3;
    const n = 96, curve = new Float32Array(n), step = new Float32Array(Math.ceil(long * 40)), beat = 2.35 + 0.25 * random();
    let lull = 0.8;
    for (let i = 0; i < n; i++) {
      const t = i / (n - 1);
      // It is lost altogether for moments: the wind up there, or one's own doubt.
      if (i % 12 === 0) lull = 0.35 + 0.65 * random();
      curve[i] = db(-10) * Math.sin(Math.PI * t) ** 1.6 * (0.55 + 0.45 * Math.sin((2 * Math.PI * i) / 24 + lull * 5)) * (0.7 + 0.3 * lull);
    }
    curve[0] = curve[n - 1] = 0;
    // Four hooves' worth of shaking, every second one harder.
    for (let i = 0; i < step.length; i++) { const p = (i / 40) * beat, f = p % 1; step[i] = (Math.floor(p) % 2 ? 0.62 : 1) * Math.exp(-3.2 * f) * Math.min(1, f * 9) + 0.08; }
    swell.gain.setValueCurveAtTime(curve, now, long);
    trot.gain.setValueCurveAtTime(step, now, long);
    high.connect(soft).connect(trot).connect(swell).connect(this.pan);
    shelf.cuts('sleigh').forEach((cut, i) => {
      const source = shelf.source(ctx, 'sleigh'), margin = 0.08, rate = i ? 1.13 : 1.04;
      source.loop = true; source.loopStart = cut.at + margin; source.loopEnd = cut.at + cut.for - margin;
      source.playbackRate.value = rate;
      source.connect(high);
      source.start(now, source.loopStart); source.stop(now + long);
      release(source, ...(i ? [high, soft, trot, swell] : []));
      this.bells.push({ source, rate, dial: new Dial(source.playbackRate, 0.4) });
    });
    const at = now + long * 0.95, note = shelf.cuts('chime')[1], source = shelf.source(ctx, 'chime'), gain = ctx.createGain(), dull = ctx.createBiquadFilter();
    dull.type = 'lowpass'; dull.frequency.value = 2600; dull.Q.value = 0.3;
    gain.gain.setValueAtTime(0, at); gain.gain.linearRampToValueAtTime(db(-21), at + 0.03);
    source.playbackRate.value = 2 ** (3 / 12);
    source.connect(dull).connect(gain).connect(this.pan);
    release(source, dull, gain);
    source.start(at, note.at, note.for);
  }

  stop(): void { this.pan.disconnect(); }
}
