import { Dark } from './dark';
import { Blower, Draft, Feed, type Home, Strings } from './home';
import { Clock, Goes, Mantel, Radio, Television } from './indoors';
import type { Mains } from './mains';
import { Hinge, Lamp, Payphone, Spruce, Swing, ToyTrain, Vent, loop } from './outdoors';
import { type Kind, type Place, type Source, bearing, fall } from './place';
import { Dial, type Row, type Shelf, clamp, db, release, smooth } from './shelf';
import type { Listener } from './soundscape';
import { Baseboard, Runout } from './quiet';
import type { Lot, Thing } from './stories';
import { Caller } from './telephone';
import { Shelfclock, Tuner } from './tuner';
import { Alarm, Eaves, Embers, Fridge, Icebox, Pane, Radiator } from './widow';

/** The place as its sound knows it. With `lots` the houses tell their stories (stories.ts), and those named in `open` can be walked into: without it, all that open.ts knows. `things` is what stands about, by the names plan/plan.json has: some of it is heard. */
export interface World { tile: [number, number]; sources: Source[]; lots?: Lot[]; open?: string[]; things?: Thing[] }

/** How far off each kind is worth playing at all, and how many at once. */
const KINDS: Record<Kind, [reach: number, most: number]> = { tv: [17, 3], music: [62, 2], furnace: [24, 2], hum: [19, 2], clock: [9, 2], creak: [52, 1], train: [34, 1], payphone: [60, 1], hinge: [13, 1], spruce: [6, 1],
  party: [27, 1], runout: [9.5, 1], railway: [10, 1], mantel: [11, 1], fire: [10, 2], static: [10, 1], fridge: [11, 1], duct: [17, 1], monitor: [9, 1], strings: [6, 1], draft: [8, 1], feed: [13, 1],
  radiator: [9.5, 2], icebox: [8.5, 1], kettle: [6, 1], embers: [6, 1], pane: [5, 1], line: [2.9, 1], alarm: [5, 1], eaves: [9, 2], shelfclock: [7, 1], piano: [40, 1], baseboard: [7, 2] };
/** What must have arrived first (LATER in shelf.ts). */
const NEEDS: Partial<Record<Kind, Row>> = { hinge: 'creak', spruce: 'glass', party: 'party', runout: 'runout', fire: 'fire', static: 'static', fridge: 'fridge', duct: 'blower', monitor: 'monitor', draft: 'draft',
  radiator: 'knock', icebox: 'icebox', kettle: 'kettle', embers: 'ember', pane: 'knock', line: 'line', eaves: 'draft', baseboard: 'duct', piano: 'piano' };
/** Kinds whose hum and breath are part of the town's. */
const ELECTRIC = new Set<Kind>(['tv', 'music', 'furnace', 'hum', 'train', 'payphone', 'party', 'railway', 'static', 'fridge', 'duct', 'feed', 'icebox']);

/**
 * Everything that sounds in one spot, each played only while it is near enough. Under them lies what nobody notices until it stops: all the
 * transformers, fans and refrigerators of a street together, too low and too even to be a sound of its own.
 */
export class Neighborhood {
  private playing = new Map<Source, Place>();
  private leaving: [at: number, place: Place][] = [];
  private dark: Dark;
  /** Who rings the payphone in the park. */
  private caller: Caller | null;
  private town: { hum: OscillatorNode; air: AudioBufferSourceNode; dull: BiquadFilterNode; juice: GainNode; loud: GainNode; pan: StereoPannerNode; dials: Record<'juice' | 'loud' | 'pan', Dial> };

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private out: AudioNode, private world: World, private mains: Mains, private random: () => number, private home: Home) {
    const hum = ctx.createOscillator(), air = loop(ctx, shelf, 'vent', 0.62, random()), dull = ctx.createBiquadFilter(), low = ctx.createGain(), juice = ctx.createGain(), loud = ctx.createGain(), pan = ctx.createStereoPanner();
    hum.setPeriodicWave(ctx.createPeriodicWave(new Float32Array([0, 0, 0, 0, 0]), new Float32Array([0, 1, 0.5, 0.18, 0.16])));
    hum.frequency.value = 120; low.gain.value = 0.085;
    dull.type = 'lowpass'; dull.frequency.value = 520; dull.Q.value = 0.4;
    juice.gain.value = loud.gain.value = 0;
    hum.connect(low).connect(dull); air.connect(dull);
    dull.connect(juice).connect(loud).connect(pan).connect(out);
    hum.start();
    this.town = { hum, air, dull, juice, loud, pan, dials: { juice: new Dial(juice.gain, 0.5), loud: new Dial(loud.gain, 0.6), pan: new Dial(pan.pan, 0.3) } };
    this.town.dials.loud.set(0, ctx.currentTime);
    this.dark = new Dark(ctx, shelf, out, world, random);
    const booth = world.sources.find((s) => s.kind === 'payphone');
    this.caller = booth ? new Caller(ctx, shelf, out, booth, random) : null;
  }

  get calling(): boolean { return !!this.caller?.calling; }
  /** Light came back while nobody listened: whoever rang has hung up. */
  hush(now: number): void { this.caller?.over(now); }

  private make(s: Source): Place {
    const { ctx, shelf, random } = this, out = this.home.holds(s) ? this.home.input : this.out;
    if (s.kind === 'fridge' && this.home.holds(s)) return new Fridge(ctx, shelf, out, s, random);
    if (s.kind === 'runout') return new Runout(ctx, shelf, out, s);
    if (Goes.has(s.kind)) return new Goes(ctx, shelf, out, s, s.kind);
    switch (s.kind) {
      case 'tv': return new Television(ctx, shelf, out, s, random);
      case 'music': return new Radio(ctx, shelf, out, s);
      case 'clock': return new Clock(ctx, shelf, out, s, random);
      case 'furnace': return new Vent(ctx, shelf, out, s, random);
      case 'hum': return new Lamp(ctx, out, s, false);
      case 'creak': return new Swing(ctx, shelf, out, s, random);
      case 'hinge': return new Hinge(ctx, shelf, out, s, random);
      case 'spruce': return new Spruce(ctx, shelf, out, s, random);
      case 'train': return new ToyTrain(ctx, shelf, out, s, random);
      case 'payphone': return new Payphone(ctx, out, s, random, () => this.calling);
      case 'mantel': return new Mantel(ctx, shelf, out, s, random);
      case 'duct': return new Blower(ctx, shelf, out, s, random);
      case 'feed': return new Feed(ctx, shelf, out, s, this.home.near, random);
      case 'strings': return new Strings(ctx, out, s);
      case 'draft': return new Draft(ctx, shelf, out, s, random);
      case 'radiator': return new Radiator(ctx, shelf, out, s, random);
      case 'icebox': return new Icebox(ctx, shelf, out, s, random);
      case 'embers': return new Embers(ctx, shelf, out, s, random);
      case 'pane': return new Pane(ctx, shelf, out, s, random);
      case 'eaves': return new Eaves(ctx, shelf, out, s, random);
      case 'shelfclock': return new Shelfclock(ctx, shelf, out, s, random);
      case 'piano': return new Tuner(ctx, shelf, out, s, random);
      case 'baseboard': return new Baseboard(ctx, shelf, out, s, random);
      case 'alarm': return new Alarm(ctx, shelf, out, s, random);
    }
  }

  /** `cover` as in Sound.update; `keen` is what quiet has done to the ears, 1 for nothing; `busy` while something passes over. */
  update(who: Listener, cover: number, keen: number, now: number, gust: number, busy = false): void {
    const { world, mains, playing } = this;
    // Deep among the trees nothing is left; towards their end it comes back.
    const through = 1 - 0.97 * smooth(0.5, 0.95, cover);
    const all = world.sources.filter((s) => KINDS[s.kind]).map((s) => ({ s, at: bearing(s, who, world.tile) }));
    const wanted = new Set<Source>();
    for (const [kind, [reach, most]] of Object.entries(KINDS) as [Kind, [number, number]][]) {
      // Whatever plays already is let go a little later than it would be taken up.
      const near = all.filter(({ s, at }) => s.kind === kind && at.d < reach && (!NEEDS[kind] || this.shelf.has(NEEDS[kind]))).sort((a, b) => a.at.d - (playing.has(a.s) ? 1.5 : 0) - b.at.d + (playing.has(b.s) ? 1.5 : 0));
      for (const { s } of near.slice(0, most)) wanted.add(s);
    }
    for (const [s, place] of playing) if (!wanted.has(s)) { place.leave(now); this.leaving.push([now + 1.6, place]); playing.delete(s); }
    for (const [at, place] of this.leaving) if (at <= now) place.stop();
    this.leaving = this.leaving.filter(([at]) => at > now);
    let much = 0, side = 0;
    for (const { s, at } of all) {
      const up = mains.at(s.circuit);
      if (ELECTRIC.has(s.kind)) { const share = 1 / (1 + (at.d / 20) ** 2); much += share * up; side += share * up * at.right; }
      if (!wanted.has(s)) continue;
      let place = playing.get(s);
      if (!place) { place = this.make(s); playing.set(s, place); }
      place.update({ now, at: this.home.seen(s, at, who), up, keen, through, gust, home: this.home.of(s) });
    }
    this.dark.update(who, mains.dark, keen, now);
    if (this.caller) {
      const at = bearing(this.caller.source, who, world.tile);
      this.caller.listen(now, at.d, busy || this.dark.barking, this.home.within > 0.3 || cover > 0.6);
      this.caller.update({ now, at, up: 1, keen, through, gust, home: null });
    }
    const { dials } = this.town;
    dials.juice.set(much > 0.001 ? 1 : 0, now);
    // Many far ones make one near one; it grows no louder for standing in the middle of them.
    dials.loud.set(db(-15.5) * (much / (much + 1.2)) * keen * (1 - 0.9 * smooth(0.55, 1, cover)), now);
    dials.pan.set(0.7 * clamp(side / Math.max(much, 0.05), -1, 1), now);
  }

  /** The power goes: everything at once, and the blow that did it. With `call` somebody will ring, if that can be heard from here; says whether. */
  cut(who: Listener, now: number, call = false): boolean {
    for (const place of this.playing.values()) place.cut(now);
    this.dark.cut(who, now);
    const { hum, juice, dials } = this.town;
    juice.gain.cancelAndHoldAtTime?.(now);
    dials.juice.jump(0, now, 0.06);
    hum.detune.setValueAtTime(0, now); hum.detune.linearRampToValueAtTime(-320, now + 0.24); hum.detune.setValueAtTime(0, now + 1);
    // Always off to the same side of the world.
    this.play('thump', now, db(-12), 1, 900, -Math.sin(0.9 - who.yaw) * 0.45);
    return call && this.home.within < 0.3 && !!this.caller?.expect(now, bearing(this.caller.source, who, this.world.tile).d);
  }

  private play(what: 'thump' | 'relay' | 'tink', when: number, loud: number, rate: number, tone: number, side: number): void {
    const { ctx } = this, all = this.shelf.cuts('power').filter((c) => c.what === what), cut = all[Math.floor(this.random() * all.length)];
    const source = this.shelf.source(ctx, 'power'), dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    source.playbackRate.value = rate; dull.type = 'lowpass'; dull.frequency.value = tone; dull.Q.value = 0.4; gain.gain.value = loud; pan.pan.value = clamp(side, -0.8, 0.8);
    source.connect(dull).connect(gain).connect(pan).connect(this.out);
    release(source, dull, gain, pan);
    source.start(when, cut.at, cut.for);
  }

  /** One circuit comes back: a switch falls to, everything in the house hums too loud for a moment, the refrigerator shudders into its round. What talks and sings there finds its own way back. */
  back(circuit: number, who: Listener, keen: number, now: number): void {
    const own = this.world.sources.filter((s) => s.circuit === circuit).map((s) => bearing(s, who, this.world.tile)).sort((a, b) => a.d - b.d)[0];
    this.dark.back(circuit, who, keen, now);
    this.caller?.over(now);
    const { ctx, random } = this, d = own?.d ?? 60, side = (own?.right ?? 2 * random() - 1) * 0.75, near = smooth(30, 4, d), at = now + 0.02;
    // Far ones carry better than they would past other people's humming.
    const loud = db(fall(d, 4, 17 - 5 * smooth(1.2, 1.7, keen))) * keen;
    this.play('relay', at, db(-15) * loud, 0.95 + 0.2 * random(), 700 + 2600 * near, side);
    if (random() < 0.5) this.play('relay', at + 0.09 + 0.06 * random(), db(-22) * loud, 1.25, 700 + 2600 * near, side);
    this.play('relay', at + 0.75 + 0.5 * random(), db(-19) * loud, 0.5, 260, side);
    for (let i = 0, t = at + 0.25; i < 3; i++, t += 0.12 + 0.5 * random()) this.play('tink', t, db(-26) * loud, 1 + 0.2 * random(), 1500 + 3000 * near, side);
    const hum = ctx.createOscillator(), dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    hum.setPeriodicWave(ctx.createPeriodicWave(new Float32Array(9), new Float32Array([0, 1, 0.6, 0.3, 0.35, 0.12, 0.2, 0.08, 0.12])));
    hum.frequency.value = 120;
    // The voltage climbs, and the note bends up to its place.
    hum.detune.setValueAtTime(-90, at); hum.detune.linearRampToValueAtTime(0, at + 0.35);
    dull.type = 'lowpass'; dull.Q.value = 0.4; dull.frequency.value = 380 + 900 * near;
    pan.pan.value = side;
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(db(-24) * loud, at + 0.09);
    gain.gain.setTargetAtTime(db(-36) * loud, at + 0.16, 0.22);
    gain.gain.setTargetAtTime(0, at + 3.2 + 2 * random(), 0.8);
    hum.connect(dull).connect(gain).connect(pan).connect(this.out);
    release(hum, dull, gain, pan);
    hum.start(at); hum.stop(at + 10);
  }

  stop(): void {
    for (const place of [...this.playing.values(), ...this.leaving.map((l) => l[1])]) place.stop();
    this.playing.clear(); this.leaving = [];
    this.caller?.stop();
    const { hum, air, dull, juice, loud, pan } = this.town;
    hum.stop(); air.stop();
    for (const n of [hum, air, dull, juice, loud, pan]) n.disconnect();
  }
}
