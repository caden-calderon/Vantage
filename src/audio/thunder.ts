import { seeded } from '../core/random';
import { Deck, Dial, type Row, type Shelf, clamp, db, release, smooth } from './shelf';
import type { Listener } from './soundscape';

/** Seconds of noise kept for the ground's own share, and points in the curve of a swell. */
const NOISE = 6, POINTS = 96;

/** What of one recording is played: from where in it, for how long, how fast, how loud, and what is left of its treble at first and at the end. */
interface Part { row: Row; which: number; skip: number; rate: number; loud: number; when: number; rise: number; bright: number; dull: number; bearing: number; wide: number }

/**
 * Thunder, by how far off it is. Three kinds of recording run into one another: within a few hundred metres a tearing crack and a
 * bang; out to a kilometre or so blunter blows; beyond that only the roll. Whatever is loudest, the roll follows, over noise so low it is
 * more felt than heard. Falling snow takes the treble away with distance, and all of it goes through a limiter. No two come out alike.
 */
export class Thunder {
  private decks: Record<'crack' | 'clap' | 'thunder', Deck<number>>;
  private noise: AudioBuffer;
  private bus: GainNode;
  private near: { pan: Dial; bearing: number; wide: number; until: number }[] = [];

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, out: AudioNode, private random: () => number) {
    const deck = (row: Row) => new Deck(shelf.cuts(row).map((_, i) => i), random);
    this.decks = { crack: deck('crack'), clap: deck('clap'), thunder: deck('thunder') };
    this.noise = ctx.createBuffer(1, NOISE * ctx.sampleRate, ctx.sampleRate);
    const d = this.noise.getChannelData(0), hiss = seeded(9);
    for (let i = 0; i < d.length; i++) d[i] = hiss() * 2 - 1;
    // The bang may come with everything else at its loudest: this keeps it below what a speaker, or an ear, should be given.
    this.bus = ctx.createGain();
    const limit = ctx.createDynamicsCompressor(), after = ctx.createGain();
    limit.threshold.value = -8; limit.knee.value = 6; limit.ratio.value = 20; limit.attack.value = 0.001; limit.release.value = 0.22;
    // The browser turns the whole up to make good what it holds down: taken back again.
    after.gain.value = db(-4.6 + 3);
    this.bus.connect(limit).connect(after).connect(out);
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

  private play(p: Part): number {
    const { ctx } = this, cut = this.shelf.cuts(p.row)[p.which], source = this.shelf.source(ctx, p.row), seconds = (cut.for - p.skip - 0.05) / p.rate;
    // Two filters, or what is left of the treble would still tell how near the recording was.
    const first = ctx.createBiquadFilter(), second = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    source.playbackRate.value = p.rate;
    for (const f of [first, second]) { f.Q.value = 0.3; f.frequency.setValueAtTime(p.bright, p.when); f.frequency.exponentialRampToValueAtTime(p.dull, p.when + seconds); }
    source.connect(first).connect(second).connect(gain).connect(pan).connect(this.bus);
    release(source, first, second, gain, pan);
    source.start(p.when, cut.at + p.skip);
    if (p.rise > 0.05) this.swell(source, gain, p.when, seconds, p.rise, p.loud);
    // A bang has its own shape: all of it, from its first instant.
    else { gain.gain.setValueAtTime(0, p.when); gain.gain.linearRampToValueAtTime(p.loud, p.when + Math.max(0.002, p.rise)); source.stop(p.when + seconds + 0.05); }
    this.near.push({ pan: new Dial(pan.pan, 0.15), bearing: p.bearing, wide: p.wide, until: p.when + seconds });
    return seconds;
  }

  /** Metres off, 50 to 5000; the way it lies, counted as the walker's yaw is (0 along -z, a quarter turn left is -x); and how strong, about 0.3 to 1.3. */
  roll(distance: number, bearing: number, power: number): void {
    const { ctx, random, decks } = this, d = Math.max(50, distance), now = ctx.currentTime + 0.02, vary = (by: number) => 1 - by + 2 * by * random();
    const far = clamp((d - 800) / 4200), strong = clamp(power, 0.1, 1.5);
    // How much of each kind there is at this distance: they cross over at about 350 and 1100 metres. Equal power, so nothing sinks between.
    const away = Math.log2(d), crack = Math.cos((Math.PI / 2) * smooth(Math.log2(170), Math.log2(700), away)), roll = Math.sin((Math.PI / 2) * smooth(Math.log2(120), Math.log2(1900), away));
    const clap = Math.sin((Math.PI / 2) * smooth(Math.log2(130), Math.log2(480), away)) * Math.cos((Math.PI / 2) * smooth(Math.log2(700), Math.log2(2400), away));
    // Snow and air take the treble first: some 9 kHz are left close by, 2 at three hundred metres, a few hundred hertz at a kilometre.
    const bright = clamp(9500 * (d / 80) ** -1.12, 420, 14000);
    let end = 0;
    if (crack > 0.03) {
      const loud = db(2.5 - 14 * smooth(Math.log2(60), Math.log2(600), away)) * crack * strong, which = decks.crack.draw();
      end = Math.max(end, this.play({ row: 'crack', which, skip: 0, rate: vary(0.05), loud, when: now, rise: 0.002 + 0.03 * smooth(150, 600, d), bright, dull: Math.min(bright, 700), bearing, wide: 0.35 }));
    }
    if (clap > 0.03) {
      const loud = db(-3.5 - 5 * smooth(Math.log2(250), Math.log2(2400), away)) * clap * strong;
      end = Math.max(end, this.play({ row: 'clap', which: decks.clap.draw(), skip: 0, rate: (1 - 0.1 * smooth(300, 1500, d)) * vary(0.05), loud, when: now + 0.02, rise: 0.012 + 0.5 * smooth(350, 1800, d) ** 2, bright: bright * 1.1, dull: Math.min(bright, 420), bearing, wide: 0.45 }));
    }
    if (roll > 0.03) {
      // Two or three real rolls, slowed by different amounts, swelling in their own time.
      const loud = db(-0.5 - 1.5 * far ** 0.8) * strong * roll, dull = Math.max(340, 720 * Math.exp(-0.7 * far)) * vary(0.15), parts = 2 + (random() < 0.45 ? 1 : 0), late = 0.9 * (1 - roll);
      // Different rolls from different parts of the sky at once: the farther, the wider it lies. Two at least begin nearly together, a little to either side.
      const side = random() < 0.5 ? -1 : 1, spread = 0.7 + 0.6 * far;
      let start = late;
      for (let i = 0; i < parts; i++) {
        const turn = side * (i === 0 ? 1 : i === 1 ? -1 : 0.4) * spread * (0.8 + 0.4 * random());
        const seconds = this.play({ row: 'thunder', which: decks.thunder.draw(), skip: random() * 2, rate: (0.92 - 0.2 * far) * (0.86 + 0.24 * random()), loud: loud * (i > 1 ? 0.45 + 0.35 * random() : i ? 0.75 : 0.85), when: now + start,
          rise: (0.7 + 3 * far) * (0.8 + 0.5 * random()), bright: dull * 1.35, dull: dull * 0.55, bearing: bearing + turn, wide: 0.75 });
        end = Math.max(end, start + seconds);
        start += i ? 1.5 + 4.5 * random() : 0.3 + 0.9 * random();
      }
    }
    // The ground's share. Close by it comes with the bang.
    const seconds = end * (0.45 + 0.35 * roll), loud = db(-4.5 - 6 * far ** 0.8 + 3 * crack) * strong * (1.3 - 0.4 * crack);
    for (const side of [-1, 1]) {
      // A different stretch of noise for either ear, or it would sit in the middle of the head.
      const low = ctx.createBufferSource(), only = ctx.createBiquadFilter(), again = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
      low.buffer = this.noise; low.loop = true; pan.pan.value = 0.7 * side;
      for (const f of [only, again]) { f.type = 'bandpass'; f.frequency.value = 40 + 10 * crack; f.Q.value = 0.9; }
      low.connect(only).connect(again).connect(gain).connect(pan).connect(this.bus);
      release(low, only, again, gain, pan);
      low.start(now, random() * NOISE);
      this.swell(low, gain, now, seconds, 0.12 + 1.4 * roll + 2.5 * far, loud);
    }
  }

  /** It stays where it is while the head turns. */
  update(who: Listener, now: number): void {
    this.near = this.near.filter((n) => n.until > now);
    for (const n of this.near) n.pan.set(n.wide * Math.sin(who.yaw - n.bearing), now);
  }
}
