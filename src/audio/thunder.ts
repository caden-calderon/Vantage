import { seeded } from '../core/random';
import { Deck, Dial, type Shelf, clamp, db, release } from './shelf';
import type { Listener } from './soundscape';

/** Seconds of noise kept for the ground's own share, and points in the curve of a swell. */
const NOISE = 6, POINTS = 96;

/**
 * Thunder inside snow clouds. Falling snow takes the crack out of it and leaves a long roll that seems to come from all of one side of
 * the sky. Each is two or three real rolls, slowed by different amounts, dulled by the distance and swelling in their own time,
 * over noise so low it is more felt than heard. No two come out alike.
 */
export class Thunder {
  private rolls: Deck<number>;
  private noise: AudioBuffer;
  private near: { pan: Dial; bearing: number; wide: number; until: number }[] = [];

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private random: () => number) {
    this.rolls = new Deck(shelf.cuts('thunder').map((_, i) => i), random);
    this.noise = ctx.createBuffer(1, NOISE * ctx.sampleRate, ctx.sampleRate);
    const d = this.noise.getChannelData(0), hiss = seeded(9);
    for (let i = 0; i < d.length; i++) d[i] = hiss() * 2 - 1;
  }

  /** From nothing up to full and away again, wavering slowly on the way. */
  private swell(source: AudioBufferSourceNode, gain: GainNode, when: number, seconds: number, rise: number, loud: number): void {
    const { random } = this, a = random() * 9, b = random() * 9, curve = new Float32Array(POINTS);
    for (let i = 0; i < POINTS; i++) {
      const t = (i / (POINTS - 1)) * seconds, up = clamp(t / rise), down = clamp((seconds - t) / (seconds * 0.45));
      curve[i] = loud * Math.sin((Math.PI / 2) * up) ** 2 * Math.sin((Math.PI / 2) * down) ** 2 * (0.72 + 0.2 * Math.sin(a + t * 1.1) + 0.08 * Math.sin(b + t * 2.9));
    }
    gain.gain.value = 0;
    gain.gain.setValueCurveAtTime(curve, when, seconds);
    source.stop(when + seconds + 0.05);
  }

  /** Metres off, 800 to 5000; the way it lies, counted as the walker's yaw is (0 along -z, a quarter turn left is -x); and how strong, about 0.3 to 1.3. */
  roll(distance: number, bearing: number, power: number): void {
    const { ctx, random } = this, far = clamp((distance - 800) / 4200), now = ctx.currentTime + 0.02;
    const loud = db(1.5 - 11 * far ** 0.8) * clamp(power, 0.1, 1.5), dull = 720 * Math.exp(-1.2 * far) * (0.85 + 0.3 * random());
    const parts = 2 + (random() < 0.45 ? 1 : 0);
    let start = 0, end = 0;
    for (let i = 0; i < parts; i++) {
      const row = this.shelf.cuts('thunder')[this.rolls.draw()], source = this.shelf.source(ctx, 'thunder'), rate = (0.92 - 0.2 * far) * (0.86 + 0.24 * random());
      // Two filters, or what is left of the treble would still tell how near the recording was.
      const first = ctx.createBiquadFilter(), second = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
      const skip = random() * 2, seconds = (row.for - skip - 0.1) / rate, when = now + start;
      source.playbackRate.value = rate;
      for (const f of [first, second]) { f.Q.value = 0.3; f.frequency.setValueAtTime(dull * 1.35, when); f.frequency.exponentialRampToValueAtTime(dull * 0.55, when + seconds); }
      source.connect(first).connect(second).connect(gain).connect(pan).connect(this.out);
      release(source, first, second, gain, pan);
      source.start(when, row.at + skip);
      this.swell(source, gain, when, seconds, (1.3 + 2.4 * far) * (0.8 + 0.5 * random()), loud * (i ? 0.45 + 0.35 * random() : 1));
      this.near.push({ pan: new Dial(pan.pan, 0.15), bearing: bearing + (i ? (random() - 0.5) * 1.1 : 0), wide: 0.5 - 0.2 * far, until: when + seconds });
      end = Math.max(end, start + seconds);
      start += 1.2 + 4.5 * random();
    }
    const low = ctx.createBufferSource(), only = ctx.createBiquadFilter(), again = ctx.createBiquadFilter(), gain = ctx.createGain(), seconds = end * 0.8;
    low.buffer = this.noise; low.loop = true;
    for (const f of [only, again]) { f.type = 'bandpass'; f.frequency.value = 38; f.Q.value = 0.9; }
    low.connect(only).connect(again).connect(gain).connect(this.out);
    release(low, only, again, gain);
    low.start(now, random() * NOISE);
    this.swell(low, gain, now, seconds, 1.5 + 2.5 * far, loud * 1.3);
  }

  /** It stays where it is while the head turns. */
  update(who: Listener, now: number): void {
    this.near = this.near.filter((n) => n.until > now);
    for (const n of this.near) n.pan.set(n.wide * Math.sin(who.yaw - n.bearing), now);
  }
}
