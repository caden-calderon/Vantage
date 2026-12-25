import { loop } from './outdoors';
import { toward } from './place';
import { Deck, Dial, type Shelf, clamp, db, release, smooth } from './shelf';
import type { Listener } from './soundscape';

/** The way the little wind there is comes from, counted as yaw is. */
const WINDWARD = 2.2;

/** How much of the trees here are spruces rather than bare maples, 0 to 1, in stands of thirty metres or so that repeat with the world. */
const spruces = (x: number, z: number, [w, d]: readonly [number, number]): number => {
  const u = (2 * Math.PI * x) / w, v = (2 * Math.PI * z) / d;
  return smooth(-0.55, 0.55, Math.sin(4 * u + 1.3 * Math.sin(2 * v)) * Math.cos(3 * v + 0.7) + 0.4 * Math.sin(7 * v - 3 * u + 2));
};

/**
 * Snow falling, which is mostly what it takes away: a close hush without any echo, and flakes ticking on the hood. Wind is only ever in trees:
 * thin and dry in the bare maples, a low breath in the spruces. Now and then a bough lets go of its load.
 */
export class Air {
  private loops: AudioBufferSourceNode[] = [];
  private nodes: AudioNode[] = [];
  private dials: Record<'hush' | 'shelf' | 'flakes' | 'twigs' | 'thin' | 'breath' | 'open' | 'pan', Dial>;
  private bough: number;
  /** When the frost next splits a trunk. */
  private crack: number;
  /** Ears just struck by a sudden silence hear nothing at first. */
  private stun = 0;
  private deep: Deck<number>;
  private scuff: Deck<number>;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private tile: readonly [number, number], private random: () => number) {
    const start = (row: 'hush' | 'flakes' | 'breeze' | 'twigs', rate: number) => { const l = loop(ctx, shelf, row, rate, random()); this.loops.push(l); return l; };
    const keep = <T extends AudioNode>(n: T): T => { this.nodes.push(n); return n; };
    const filter = (type: BiquadFilterType, frequency: number, q = 0.5) => { const f = keep(ctx.createBiquadFilter()); f.type = type; f.frequency.value = frequency; f.Q.value = q; return f; };
    const gain = () => { const g = keep(ctx.createGain()); g.gain.value = 0; return g; };
    const hush = gain(), bright = filter('highshelf', 1500), flakes = gain();
    start('hush', 1).connect(filter('highpass', 170)).connect(bright).connect(filter('lowpass', 8000)).connect(hush).connect(out);
    // Two rounds of different lengths, so the same ticks never fall together again.
    const ticks = filter('lowpass', 9000);
    start('flakes', 1).connect(ticks); start('flakes', 0.83).connect(ticks);
    ticks.connect(flakes).connect(out);
    const pan = keep(ctx.createStereoPanner()), twigs = gain(), thin = filter('bandpass', 900, 0.4), breath = gain(), open = filter('lowpass', 320);
    const bare = filter('highpass', 260);
    start('twigs', 1).connect(bare); start('twigs', 0.79).connect(bare);
    bare.connect(thin).connect(twigs).connect(pan);
    const low = filter('highpass', 110);
    start('breeze', 0.9).connect(open); start('breeze', 0.71).connect(open);
    open.connect(low).connect(breath).connect(pan);
    pan.connect(out);
    this.dials = { hush: new Dial(hush.gain, 0.5), shelf: new Dial(bright.gain, 0.4, true), flakes: new Dial(flakes.gain, 0.6), twigs: new Dial(twigs.gain, 0.5), thin: new Dial(thin.frequency, 0.4, true), breath: new Dial(breath.gain, 0.5), open: new Dial(open.frequency, 0.4, true), pan: new Dial(pan.pan, 0.2) };
    this.deep = new Deck(shelf.cuts('deep').map((_, i) => i), random);
    this.scuff = new Deck(shelf.cuts('scuff').map((_, i) => i), random);
    this.bough = ctx.currentTime + 25 + 50 * random(); this.crack = ctx.currentTime + 30 + 60 * random();
  }

  /** `gust` is 1 on average, `cover` 0 in the open to 1 deep among trees, `keen` what quiet has done to the ears, `within` 1 under a roof, where no flake reaches the hood,
   * `deep` 1 in the middle of the woods, where the wind does not get to and the snow takes everything there is. */
  update(who: Listener, gust: number, cover: number, keen: number, now: number, within = 0, deep = 0): void {
    const { dials } = this, blow = clamp((gust - 0.3) / 1.4), own = clamp(who.speed / 2.7) ** 2, needles = spruces(who.x, who.z, this.tile), woods = smooth(0.08, 0.7, cover);
    // Trees catch much of the snow, and hold still what little moved in the open.
    this.stun *= Math.exp(-1 / 15 / 2.6);
    dials.hush.set(db(-10.8 - 4 * woods - 2.5 * deep + 1.2 * (keen - 1) - 5.5 * this.stun), now);
    dials.shelf.set(-6 + 1.5 * blow - 3 * woods - 2.5 * deep, now);
    dials.flakes.set(db(-14 - 5 * woods - 2 * deep + 2 * blow - 9 * this.stun) * keen ** 1.4 * (1 - within) ** 2, now);
    // The street has its few maples; there is always a trace of them.
    dials.twigs.set(db(-32 + 12 * blow ** 1.2) * (0.16 + 1.1 * woods * (1 - 0.75 * needles)) * (1 - 0.55 * deep), now);
    dials.thin.set(700 + 900 * blow, now);
    dials.breath.set(db(-29 + 11 * blow ** 1.3) * woods * (0.25 + needles) * (1 - 0.7 * deep) + db(-33) * own, now);
    dials.open.set(230 + 330 * blow ** 1.4 + 140 * own, now);
    dials.pan.set(0.4 * toward(WINDWARD, who), now);
    if (now > this.bough) {
      this.bough = now + 35 + 85 * this.random() - 15 * woods;
      if (cover > 0.12) this.drop(now + 0.05, 1 - 0.6 * this.random());
    }
    if (now > this.crack) {
      this.crack = now + 55 + 130 * this.random();
      if (cover > 0.5 && within < 0.5 && this.shelf.has('frost')) this.split(now + 0.05, this.random() ** 1.6);
    }
  }

  /** Everything else has just stopped. */
  hold(): void { this.stun = 1; }

  /** Sap that has frozen in a trunk, and makes room for itself: one dull knock, nearly always some way off. */
  private split(when: number, near: number): void {
    const { ctx, random, shelf } = this, cuts = shelf.cuts('frost'), cut = cuts[Math.floor(random() * cuts.length)], source = shelf.source(ctx, 'frost'), dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    source.playbackRate.value = 0.8 + 0.3 * random(); dull.type = 'lowpass'; dull.Q.value = 0.4; dull.frequency.value = 620 + 1700 * near ** 2; pan.pan.value = 1.4 * (random() - 0.5);
    // Nobody is to jump: what is near has lost its edge as well.
    gain.gain.setValueAtTime(0, when); gain.gain.linearRampToValueAtTime(db(-13 + 8 * near), when + 0.012);
    source.connect(dull).connect(gain).connect(pan).connect(this.out);
    release(source, dull, gain, pan);
    source.start(when, cut.at, cut.for);
  }

  /** Snow sliding off a bough: a hiss on its way down, then a soft heap. */
  private drop(when: number, near: number): void {
    const { ctx, random, shelf } = this, dull = ctx.createBiquadFilter(), pan = ctx.createStereoPanner(), sum = ctx.createGain();
    dull.type = 'lowpass'; dull.frequency.value = 500 + 1100 * near ** 2; dull.Q.value = 0.3;
    pan.pan.value = 1.4 * (random() - 0.5); sum.gain.value = db(-15 - 11 * (1 - near));
    dull.connect(pan).connect(sum).connect(this.out);
    const play = (row: 'deep' | 'scuff', index: number, at: number, loud: number, rate: number, rise: number) => {
      const cut = shelf.cuts(row)[index], source = shelf.source(ctx, row), gain = ctx.createGain();
      source.playbackRate.value = rate;
      gain.gain.setValueAtTime(0, at); gain.gain.linearRampToValueAtTime(loud, at + rise);
      source.connect(gain).connect(dull);
      source.start(at, cut.at, cut.for);
      release(source, gain);
      return source;
    };
    play('scuff', this.scuff.draw(), when, 0.35, 0.8, 0.3);
    play('scuff', this.scuff.draw(), when + 0.35, 0.3, 0.65, 0.25);
    play('deep', this.deep.draw(), when + 0.62, 0.9, 0.55, 0.012);
    const last = play('deep', this.deep.draw(), when + 0.78, 0.5, 0.48, 0.05);
    last.addEventListener('ended', () => { for (const n of [dull, pan, sum]) n.disconnect(); });
  }

  stop(): void { for (const l of this.loops) { l.stop(); l.disconnect(); } for (const n of this.nodes) n.disconnect(); }
}
