import { Dial, type Shelf, clamp, db, smooth } from './shelf';
import type { Lean } from './lean';
import type { Listener } from './soundscape';

/** The way the wind blows over the deck, a unit vector: it comes off the lake on the +x side. */
const TO_X = -0.777, TO_Z = 0.629;

/** Heavy snowfall takes the treble and the echo out of the air: a hush, and a breeze that comes and goes with the gusts that carry the flakes. */
export class Air {
  private loops: AudioBufferSourceNode[] = [];
  private dials: Record<'hush' | 'flakes' | 'breeze' | 'open' | 'edge' | 'pan' | 'thin', Dial>;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, random: () => number) {
    const loop = (row: 'hush' | 'breeze', rate: number) => {
      const source = shelf.source(ctx, row), cut = shelf.cuts(row)[0], margin = cut.at;
      // The file holds a little of either side of the seam.
      source.loop = true; source.loopStart = cut.at + margin; source.loopEnd = cut.at + cut.for - margin;
      source.playbackRate.value = rate;
      source.start(0, source.loopStart + random() * (source.loopEnd - source.loopStart));
      this.loops.push(source);
      return source;
    };
    const filter = (type: BiquadFilterType, frequency: number, q = 0.5) => { const f = ctx.createBiquadFilter(); f.type = type; f.frequency.value = frequency; f.Q.value = q; return f; };
    // The recording's crackle above the shelf is flakes landing: near the ear, on a hood.
    const hush = ctx.createGain(), flakes = filter('highshelf', 1500), thin = filter('lowpass', 8500);
    loop('hush', 1).connect(filter('highpass', 230)).connect(flakes).connect(thin).connect(hush).connect(out);

    // Two stretches of one wind at once, so its loop never comes round the same.
    const open = filter('lowpass', 400), edge = filter('peaking', 520, 1.1), breeze = ctx.createGain(), pan = ctx.createStereoPanner();
    loop('breeze', 1).connect(open); loop('breeze', 0.81).connect(open);
    open.connect(filter('highpass', 170)).connect(edge).connect(breeze).connect(pan).connect(out);
    this.dials = { hush: new Dial(hush.gain, 0.4), flakes: new Dial(flakes.gain, 0.4, true), breeze: new Dial(breeze.gain, 0.3), open: new Dial(open.frequency, 0.3, true), edge: new Dial(edge.gain, 0.3, true), pan: new Dial(pan.pan, 0.15), thin: new Dial(thin.frequency, 0.4, true) };
  }

  /** `gust` is how hard it blows now against its mean here, 0.3 to 1.7. */
  update(who: Listener, gust: number, { wind, snowfall, air }: Lean, now: number): void {
    const { dials } = this, blow = clamp((gust - 0.3) / 1.4), rail = smooth(0.8, 2.9, Math.abs(who.x));
    // Off the lake over the near railing, or spent by the time it has crossed the deck.
    const lake = rail * (who.x > 0 ? 1 : 0.55), own = clamp(who.speed / 2.7) ** 2;
    // Fewer flakes are fewer crackles, but the snow that lies there keeps the place just as muffled.
    const snow = Math.log2(Math.max(snowfall, 0.08)), clear = 2 ** air;
    dials.hush.set(db(-12.5 + 2.2 * Math.max(snow, -2)), now);
    dials.flakes.set(-6 + 3 * blow * wind + 4.5 * snow + 4 * air, now);
    dials.thin.set(Math.min(16000, 8500 * (air < 0 ? clear ** 1.6 : clear)), now);
    const force = blow * Math.min(wind, 1.25);
    // Your own speed makes a little wind where there is none.
    dials.breeze.set(db(-27.5 + 11 * force ** 1.3 + 2.5 * lake + 3 * own) * Math.max(wind, 0.5 * own), now);
    dials.open.set((300 + 420 * force ** 1.5 + 260 * lake + 160 * own) * clear ** 0.5, now);
    dials.edge.set(5 * lake * force, now);
    // It is heard from where it comes: -to, turned into the head's own right.
    dials.pan.set(0.45 * (-TO_X * Math.cos(who.yaw) + TO_Z * Math.sin(who.yaw)), now);
  }

  stop(): void { for (const l of this.loops) { l.stop(); l.disconnect(); } }
}
