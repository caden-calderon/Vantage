import { toward } from './place';
import { Dial, type Shelf, clamp, db, release, smooth } from './shelf';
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

/**
 * Something passing very high up: harness bells, so thin that the snow might be making them, and as they go one soft note. `from` is where it
 * comes from, counted as yaw is, or a place; it passes over to the other side.
 */
export function harness(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, who: Listener, from: number | { x: number; z: number }, seconds: number, random: () => number): void {
  const now = ctx.currentTime + 0.05, direction = typeof from === 'number' ? from : Math.atan2(-(from.x - who.x), -(from.z - who.z)), long = Math.max(4, seconds);
  const high = ctx.createBiquadFilter(), soft = ctx.createBiquadFilter(), trot = ctx.createGain(), swell = ctx.createGain(), pan = ctx.createStereoPanner();
  high.type = 'highpass'; high.frequency.value = 2300; soft.type = 'lowpass'; soft.frequency.value = 6800; soft.Q.value = 0.3;
  const n = 96, curve = new Float32Array(n), side = new Float32Array(n), step = new Float32Array(Math.ceil(long * 40)), beat = 2.35 + 0.25 * random();
  let lull = 0.8;
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    // It is lost altogether for moments: the wind up there, or one's own doubt.
    if (i % 12 === 0) lull = 0.35 + 0.65 * random();
    curve[i] = db(-10) * Math.sin(Math.PI * t) ** 1.6 * (0.55 + 0.45 * Math.sin((2 * Math.PI * i) / 24 + lull * 5)) * (0.7 + 0.3 * lull);
    side[i] = clamp(0.5 * toward(direction, who) * Math.cos(Math.PI * t), -0.5, 0.5);
  }
  curve[0] = curve[n - 1] = 0;
  // Four hooves' worth of shaking, every second one harder.
  for (let i = 0; i < step.length; i++) { const p = (i / 40) * beat, f = p % 1; step[i] = (Math.floor(p) % 2 ? 0.62 : 1) * Math.exp(-3.2 * f) * Math.min(1, f * 9) + 0.08; }
  swell.gain.setValueCurveAtTime(curve, now, long);
  pan.pan.setValueCurveAtTime(side, now, long);
  trot.gain.setValueCurveAtTime(step, now, long);
  high.connect(soft).connect(trot).connect(swell).connect(pan).connect(out);
  const cuts = shelf.cuts('sleigh');
  cuts.forEach((cut, i) => {
    const source = shelf.source(ctx, 'sleigh'), margin = 0.08;
    source.loop = true; source.loopStart = cut.at + margin; source.loopEnd = cut.at + cut.for - margin;
    source.playbackRate.value = i ? 1.13 : 1.04;
    source.connect(high);
    source.start(now, source.loopStart); source.stop(now + long);
    release(source, ...(i ? [high, soft, trot, swell, pan] : []));
  });
  const at = now + long * 0.8, note = shelf.cuts('chime')[1], source = shelf.source(ctx, 'chime'), gain = ctx.createGain(), dull = ctx.createBiquadFilter(), place = ctx.createStereoPanner();
  dull.type = 'lowpass'; dull.frequency.value = 2600; dull.Q.value = 0.3; place.pan.value = side[Math.round(n * 0.8)];
  gain.gain.setValueAtTime(0, at); gain.gain.linearRampToValueAtTime(db(-21), at + 0.03);
  source.playbackRate.value = 2 ** (3 / 12);
  source.connect(dull).connect(gain).connect(place).connect(out);
  release(source, dull, gain, place);
  source.start(at, note.at, note.for);
}
