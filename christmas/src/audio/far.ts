import { toward } from './place';
import { type Shelf, clamp, db, release } from './shelf';
import type { Listener } from './soundscape';

/** Where the railway crosses the road, miles off, counted as yaw is. */
const CROSSING = -1.9;
/** Seconds between the beginnings of long, long, short, long, as they are blown at every crossing. */
const CALL = [0, 4.7, 7.9, 9.9];

/** A freight train far out in the snow, once in several minutes. It waits while the street is dark: that silence is its own. */
export class Horn {
  private due: number;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private random: () => number) { this.due = ctx.currentTime + 80 + 90 * random(); }

  update(who: Listener, dark: boolean, now: number): void {
    if (dark) { this.due = Math.max(this.due, now + 40); return; }
    if (now < this.due) return;
    this.due = now + 260 + 240 * this.random();
    this.blow(who, now + 0.1);
  }

  blow(who: Listener, when: number): void {
    const { ctx, shelf, random } = this, far = ctx.createBiquadFilter(), low = ctx.createBiquadFilter(), pan = ctx.createStereoPanner(), sum = ctx.createGain();
    far.type = 'lowpass'; far.frequency.value = 620; far.Q.value = 0.4;
    low.type = 'highpass'; low.frequency.value = 230;
    sum.gain.value = db(-14.5);
    pan.pan.value = clamp(0.6 * toward(CROSSING, who), -0.6, 0.6);
    far.connect(low).connect(sum).connect(pan).connect(this.out);
    const cuts = shelf.cuts('horn'), rate = 0.9 + 0.05 * random();
    // Sometimes the whole call, sometimes one long blast and nothing more.
    const calls = random() < 0.6 ? CALL.map((at, i) => [at, i + 1, 1 - 0.12 * i] as const) : [[0, 0, 0.8] as const];
    let last: AudioBufferSourceNode | null = null;
    for (const [at, i, loud] of calls) {
      const source = shelf.source(ctx, 'horn'), gain = ctx.createGain();
      source.playbackRate.value = rate; gain.gain.value = loud;
      // The air between is never the same from one second to the next.
      gain.gain.setValueAtTime(loud, when + at);
      for (let k = 1; k < 6; k++) gain.gain.linearRampToValueAtTime(loud * (0.62 + 0.5 * random()), when + at + k * 1.1);
      source.connect(gain).connect(far);
      release(source, gain);
      source.start(when + at, cuts[i].at, cuts[i].for);
      last = source;
    }
    last!.addEventListener('ended', () => { for (const n of [far, low, sum, pan]) n.disconnect(); });
  }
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
