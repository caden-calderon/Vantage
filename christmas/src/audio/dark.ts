import type { World } from './neighborhood';
import { loop } from './outdoors';
import { bearing, fall, toward } from './place';
import { type Shelf, clamp, db, release, smooth } from './shelf';
import type { Listener } from './soundscape';
import { type Lot, openTo } from './stories';

/** Where the dog lives, a few streets off, counted as yaw is. */
const KENNEL = 2.5;
/** A barrel of iron and glass that has burnt at three hundred degrees ticks for so long when the snow gets at it, seconds, and from no farther than that, metres. */
const COOLS = 48, TICKS = 19;
/** How loud the dog is, decibels. */
const DOG = -18.5;

/**
 * What a street says as it goes dark, and as it comes back. Voices and lamps are gone with the light; what turns has to run down first: fans in the walls, one house after the other, and the
 * refrigerators shake themselves and stand. Then there is nothing but snow, into which a lamp ticks as it cools, and far off a dog says what it thinks of it. When a house has its light
 * again its refrigerator takes a moment to begin.
 */
export class Dark {
  private houses: Lot[];
  private bark = Infinity;
  private barks = 0;
  private tick = Infinity;
  private since = 0;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private world: World, private random: () => number) {
    // Whoever's kitchen one can stand in has a refrigerator of its own.
    this.houses = (world.lots ?? []).filter((l) => !openTo(l, world.open) && l.name !== 'dark');
  }

  /** Whether the dog has not finished yet. */
  get barking(): boolean { return this.bark < Infinity; }

  /** Some way behind the middle of a front, where a kitchen is. */
  private kitchen(l: Lot, who: Listener) { return bearing({ x: l.x - 4 * Math.sin(l.yaw), y: l.y + 1, z: l.z - 4 * Math.cos(l.yaw) }, who, this.world.tile); }

  cut(who: Listener, now: number): void {
    const { world, random } = this;
    this.since = now;
    const fans = world.sources.filter((s) => s.kind === 'furnace').map((s) => bearing(s, who, world.tile)).filter((b) => b.d < 60).sort((a, b) => a.d - b.d).slice(0, 3);
    // The nearest is not the last: silence comes from one's own side of the road and goes on across it.
    fans.forEach((b, i) => this.runsOut(now, b.d, 0.7 * b.right, [2.3, 4.4, 7.2][i] * (0.9 + 0.25 * random())));
    this.houses.map((l) => this.kitchen(l, who)).filter((b) => b.d < 34).sort((a, b) => a.d - b.d).slice(0, 2).forEach((b, i) => this.shiver(2, now + 0.12 + 0.35 * i + 0.2 * random(), db(-4 + fall(b.d, 7, 20)), b.right));
    this.barks = random() < 0.8 ? 2 + Math.floor(2 * random()) : 0;
    // Before one looks up.
    this.bark = now + 4 + 1.2 * random();
    this.tick = now + 2 + 1.5 * random();
  }

  /** A fan without a motor: slower, lower, and gone. */
  private runsOut(now: number, d: number, side: number, long: number): void {
    const { ctx, shelf, random } = this, rate = 0.72 + 0.35 * random(), fan = loop(ctx, shelf, 'vent', rate, random()), dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    dull.type = 'lowpass'; dull.Q.value = 0.9; dull.frequency.setValueAtTime(620, now); dull.frequency.exponentialRampToValueAtTime(120, now + long);
    fan.playbackRate.setValueAtTime(rate, now); fan.playbackRate.exponentialRampToValueAtTime(rate * 0.22, now + long);
    gain.gain.setValueAtTime(0, now); gain.gain.linearRampToValueAtTime(db(-7.5 + fall(d, 7, 13)), now + 0.06); gain.gain.setTargetAtTime(0, now + 0.3 * long, 0.24 * long);
    pan.pan.value = clamp(side, -0.7, 0.7);
    fan.connect(dull).connect(gain).connect(pan).connect(this.out);
    release(fan, dull, gain, pan);
    fan.stop(now + 1.8 * long);
  }

  /** A compressor behind a wall that comes to a stand (2), or starts (1). */
  private shiver(which: 1 | 2, when: number, loud: number, side: number): void {
    const { ctx, shelf, random } = this;
    if (!shelf.has('icebox')) return;
    const cut = shelf.cuts('icebox')[which], source = shelf.source(ctx, 'icebox'), dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    source.playbackRate.value = 0.95 + 0.25 * random(); dull.type = 'lowpass'; dull.Q.value = 0.4; dull.frequency.value = 330; gain.gain.value = loud; pan.pan.value = clamp(0.7 * side, -0.7, 0.7);
    source.connect(dull).connect(gain).connect(pan).connect(this.out);
    release(source, dull, gain, pan);
    source.start(when, cut.at, cut.for);
  }

  /** One house has its light again. */
  back(circuit: number, who: Listener, keen: number, now: number): void {
    const lot = this.world.lots?.[circuit - 1];
    if (!lot || !this.houses.includes(lot)) return;
    const b = this.kitchen(lot, who);
    if (b.d < 40) this.shiver(1, now + 1.3 + 3.2 * this.random(), db(-5 + fall(b.d, 7, 20)) * keen, b.right);
  }

  update(who: Listener, dark: boolean, keen: number, now: number): void {
    if (!dark) { this.bark = this.tick = Infinity; return; }
    if (now >= this.bark) {
      if (this.barks <= 0 || !this.shelf.has('dog')) this.bark = Infinity;
      else { this.barks--; this.bay(now + 0.03, who, this.barks); this.bark = this.barks ? now + (this.barks === 1 ? 1.5 : 0.62) + 0.3 * this.random() : Infinity; }
    }
    if (now < this.tick) return;
    const gone = (now - this.since) / COOLS, { world, random } = this;
    this.tick = gone > 1 ? Infinity : now + (0.5 + 1.8 * random()) * (1 + 6 * gone);
    // The street lamps only: they hang high.
    const lamp = world.sources.filter((s) => s.kind === 'hum' && s.y - who.y > 4).map((s) => bearing(s, who, world.tile)).sort((a, b) => a.d - b.d)[0];
    if (lamp && lamp.d < TICKS) this.cools(now + 0.03, db(-19 - 7 * random() - 7 * gone + fall(lamp.d, 7, 20)) * smooth(TICKS, 13, lamp.d) * keen, lamp.right);
  }

  /** Glass and iron, each at its own pace. */
  private cools(when: number, loud: number, side: number): void {
    const { ctx, shelf, random } = this, all = shelf.cuts('power').filter((c) => c.what === 'tink'), cut = all[Math.floor(random() * all.length)], source = shelf.source(ctx, 'power'), thin = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    source.playbackRate.value = 1.25 + 0.7 * random(); thin.type = 'bandpass'; thin.Q.value = 0.8; thin.frequency.value = 2300 + 1500 * random(); gain.gain.value = loud; pan.pan.value = clamp(0.5 * side, -0.6, 0.6);
    source.connect(thin).connect(gain).connect(pan).connect(this.out);
    release(source, thin, gain, pan);
    source.start(when, cut.at, 0.09);
  }

  /** The last is the one that is not sure any more. Some long wall between here and there says it again. */
  private bay(when: number, who: Listener, left: number): void {
    const { ctx, shelf, random } = this, cuts = shelf.cuts('dog'), cut = cuts[Math.floor(random() * cuts.length)], side = 0.55 * toward(KENNEL, who), rate = 0.86 + 0.05 * random(), loud = DOG + (left ? 0 : -3) - 2 * random();
    for (const [late, less, tone, at] of [[0, 0, 780, side], [0.46, -9, 520, -0.7 * side]]) {
      const source = shelf.source(ctx, 'dog'), dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
      source.playbackRate.value = rate; dull.type = 'lowpass'; dull.Q.value = 0.4; dull.frequency.value = tone; gain.gain.value = db(loud + less); pan.pan.value = at;
      source.connect(dull).connect(gain).connect(pan).connect(this.out);
      release(source, dull, gain, pan);
      source.start(when + late, cut.at, cut.for);
    }
  }
}
