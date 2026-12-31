import { Dark } from './dark';
import { Engine, type Rolling } from './engine';
import { Blower, Draft, Feed, type Home, Strings } from './home';
import { Clock, Goes, Mantel, Radio, Television } from './indoors';
import type { Ground } from './floors';
import type { Mains } from './mains';
import type { House } from './open';
import { Hinge, Lamp, Payphone, Spruce, Swing, ToyTrain, Vent, loop } from './outdoors';
import { Next, Tune } from './party';
import { type Kind, type Place, type Source, bearing, fall, round } from './place';
import { Dial, RARE, type Row, type Shelf, clamp, db, release, smooth } from './shelf';
import type { Listener } from './soundscape';
import { Baseboard, Runout } from './quiet';
import { type Lot, type Thing, into } from './stories';
import { Caller } from './telephone';
import { Shelfclock, Tuner } from './tuner';
import { Amp, BOARD, Babyphone, CLICK, Campfire, Event, HAPPENS, Nextdoor, Page, Pan, Pen, Receiver, Relay, Selftimer, Sleeper, Tallclock, Tub, Wind } from './things';
import { Tap, Tape, Timer } from './vacant';
import { Answering, Benchradio, Nightradio, Offhook } from './voices';
import { Alarm, Eaves, Embers, Fridge, Icebox, Pane, Radiator } from './widow';

/** The place as its sound knows it. With `lots` the houses tell their stories (stories.ts), and those named in `open` can be walked into: without it, all that open.ts knows. `things` is what stands about, by the names plan/plan.json has: some of it is heard. `floors`: every floor there is, from which a house that nobody wrote down is read; `houses`: what became of it. */
export interface World { tile: [number, number]; sources: Source[]; lots?: Lot[]; open?: string[]; things?: Thing[]; floors?: Ground[]; houses?: Map<string, House> }

/** How far off each kind is worth playing at all, and how many at once. */
const KINDS: Record<Kind, [reach: number, most: number]> = { tv: [17, 3], music: [62, 2], furnace: [24, 2], hum: [19, 2], clock: [9, 2], creak: [52, 1], train: [34, 1], payphone: [60, 1], hinge: [13, 1], spruce: [6, 1],
  disc: [40, 1], band: [30, 1], runout: [9.5, 1], railway: [10, 1], mantel: [11, 1], fire: [10, 2], static: [10, 1], fridge: [11, 1], duct: [17, 1], monitor: [9, 1], strings: [6, 1], draft: [8, 1], feed: [13, 1],
  radiator: [9.5, 2], icebox: [8.5, 1], kettle: [6, 1], embers: [6, 1], pane: [5, 1], line: [5.5, 1], alarm: [5, 1], eaves: [9, 2], shelfclock: [7, 1], piano: [40, 1], baseboard: [7, 2], timer: [9, 1], tap: [9, 1],
  amp: [7.5, 1], tub: [9, 1], pan: [16, 1], selftimer: [9, 1], nextdoor: [17, 3], tallclock: [13, 1], page: [9, 1], pen: [7, 1], engine: [16, 2], relay: [8, 1], campfire: [22, 1], receiver: [2.9, 1], drum: [8, 1], bags: [8, 2],
  answering: [34, 1], nightradio: [18, 1], benchradio: [30, 1], babyphone: [8, 1], tape: [17, 1], sleeper: [9, 1], back_harp: [26, 1], back_lantern: [12, 1], back_line: [13, 1], back_ice: [12, 2], back_chain: [16, 1], back_rope: [12, 1], back_glass: [9, 1], candles_bell_rope: [13, 1] };
/** Metres in one frame that no train goes; and seconds in which it is let go of, and as many in which it comes up again. */
const LEAP = 1, LETS = 0.25;
/** What must have arrived first (LATER in shelf.ts). */
const NEEDS: Partial<Record<Kind, Row>> = { hinge: 'creak', spruce: 'glass', disc: 'disc', band: 'band', runout: 'runout', fire: 'fire', static: 'static', fridge: 'fridge', duct: 'blower', monitor: 'monitor', draft: 'draft',
  radiator: 'knock', icebox: 'icebox', kettle: 'kettle', embers: 'ember', pane: 'knock', eaves: 'draft', baseboard: 'duct', piano: 'piano', tap: 'drip',
  amp: 'static', tub: 'guests', pan: 'guests', selftimer: 'study', nextdoor: 'guests', tallclock: 'study', page: 'study', pen: 'study', campfire: 'fire', receiver: 'static', drum: 'guests', bags: 'yard',
  engine: 'rails', railway: 'rails', answering: 'machine', nightradio: 'night', line: 'offhook', benchradio: 'branch', babyphone: 'static', tape: 'tape', back_harp: 'yard', back_lantern: 'yard', back_line: 'yard', back_ice: 'yard', back_chain: 'yard', back_rope: 'yard', back_glass: 'glass', candles_bell_rope: 'yard' };
/** What is for one house only (RARE in shelf.ts) is fetched and unpacked once one comes so many metres from being able to hear it. */
const COMES = 30;
/** Kinds that speak. */
const SPEAKS = new Set<Kind>(['answering', 'nightradio', 'benchradio', 'babyphone', 'tape', 'line']);
/** Kinds whose hum and breath are part of the town's. */
const ELECTRIC = new Set<Kind>(['tv', 'music', 'furnace', 'hum', 'train', 'payphone', 'disc', 'band', 'railway', 'static', 'fridge', 'duct', 'feed', 'icebox', 'nightradio', 'benchradio']);

/**
 * Everything that sounds in one spot, each played only while it is near enough. Under them lies what nobody notices until it stops: all the
 * transformers, fans and refrigerators of a street together, too low and too even to be a sound of its own.
 */
export class Neighborhood {
  private playing = new Map<Source, Place>();
  private leaving: [at: number, place: Place][] = [];
  private dark: Dark;
  /** Where the party has got to. */
  private party: Next | null = null;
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
    this.caller = booth ? new Caller(ctx, shelf, out, booth, random, home.voices) : null;
  }

  get calling(): boolean { return !!this.caller?.calling; }
  /** Whatever has been done tonight, `HOUSE/deed`. */
  readonly done = new Set<string>();
  deed(house: string, name: string): void {
    const key = `${house}/${name}`, what = HAPPENS[key], lot = this.world.lots?.find((l) => l.name === house);
    if (this.done.has(key)) return;
    this.done.add(key);
    this.home.opens(house, name);
    if (!what || !lot) return;
    if (what.board) this.happens(lot, house, { at: BOARD, says: [CLICK], clear: 1.5 });
    this.happens(lot, house, what);
  }
  private happens(lot: Lot, house: string, what: (typeof HAPPENS)[string]): void {
    const [right, back, up] = what.at, c = Math.cos(lot.yaw), n = Math.sin(lot.yaw), source: Source = { kind: 'nextdoor', x: lot.x + right * c - back * n, y: lot.y + (this.world.houses?.get(house)?.floor ?? 0.5) + up, z: lot.z - right * n - back * c, circuit: 0 };
    this.home.adopt(source, lot);
    if (what.then) { const [kind, r, b, u] = what.then, s: Source = { ...source, kind, x: lot.x + r * c - b * n, y: source.y - up + u, z: lot.z - r * n - b * c }; this.home.adopt(s, lot); this.world.sources.push(s); }
    this.events.push({ source, place: new Event(this.ctx, this.shelf, this.home.input, source, what.says, this.ctx.currentTime, what.clear) });
  }
  /** What has been set going and is not over yet. */
  private events: { source: Source; place: Event }[] = [];

  /** The signalman's train: where it is, every frame, or nothing while it is not there. It is heard in his house and behind it, as two sources that take turns. */
  rolls(told: Rolling | null): void {
    let at = told;
    const { world, home } = this, lot = world.lots?.find((l) => l.name === 'engineer'), house = world.houses?.get('engineer');
    if (!at || !lot || !house) { Engine.now = null; return; }
    if (!this.train.length) {
      const { x, y, z } = at, put = (): Source => ({ kind: 'engine', x, y, z, circuit: 0 });
      this.train = [put(), put()]; this.shown = { x: at.x, y: at.y, z: at.z };
      home.adopt(this.train[0], lot);
      world.sources.push(...this.train);
    }
    // Put elsewhere out of one's sight: it is let go where it was, and taken up where it is.
    const { tile } = world, now = this.ctx.currentTime, was = this.shown, far = Math.hypot(round(at.x - was.x, tile[0]), at.y - was.y, round(at.z - was.z, tile[1])) > LEAP;
    if (far && !this.leaps) this.leaps = now + LETS;
    if (this.leaps && now < this.leaps) at = { ...was, rolling: at.rolling }; else { this.leaps = 0; this.shown = { x: at.x, y: at.y, z: at.z }; }
    Engine.gone = this.leaps > 0;
    for (const s of this.train) { s.x = at.x; s.y = at.y; s.z = at.z; }
    const [right, back] = into(lot, round(at.x - lot.x, world.tile[0]), round(at.z - lot.z, world.tile[1])), up = at.y - lot.y - house.floor, indoors = back < house.extent[3];
    Engine.now = { ...at, indoors, bridge: indoors && up > 1.8 ? smooth(-1.4, -0.9, right) * smooth(1.75, 1.25, right) : 0, trestle: indoors ? 0 : smooth(0.25, 0.7, up + house.floor) };
  }
  private train: Source[] = [];
  /** Where it is heard, and until when it is being let go of there. */
  private shown = { x: 0, y: 0, z: 0 };
  private leaps = 0;
  /** Light came back while nobody listened: whoever rang has hung up. */
  hush(now: number): void { this.caller?.over(now); }

  private make(s: Source): Place {
    const { ctx, shelf, random } = this, out = this.home.holds(s) ? (SPEAKS.has(s.kind) ? this.home.voices : this.home.input) : this.out;
    if (s.kind === 'fridge' && this.home.holds(s)) return new Fridge(ctx, shelf, out, s, random);
    if (s.kind === 'disc' || s.kind === 'band') return new Tune(ctx, shelf, out, s, s.kind, (this.party ??= new Next(ctx.currentTime)));
    if (s.kind === 'runout') return new Runout(ctx, shelf, out, s);
    if (Wind.has(s.kind)) return new Wind(ctx, shelf, out, s, random);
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
      case 'payphone': return new Payphone(ctx, out, s, random, () => !!this.caller?.busy);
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
      case 'piano': return new Tuner(ctx, shelf, out, s, random, this.done);
      case 'baseboard': return new Baseboard(ctx, shelf, out, s, random);
      case 'timer': return new Timer(ctx, shelf, out, s, random);
      case 'amp': return new Amp(ctx, shelf, out, s);
      case 'tub': return new Tub(ctx, shelf, out, s, random);
      case 'drum': return new Tub(ctx, shelf, out, s, random, 0.55);
      case 'receiver': return new Receiver(ctx, shelf, out, s, random);
      case 'pan': return new Pan(ctx, shelf, out, s, random);
      case 'selftimer': return new Selftimer(ctx, shelf, out, s, this.done);
      case 'nextdoor': return new Nextdoor(ctx, shelf, out, s, random);
      case 'tallclock': return new Tallclock(ctx, shelf, out, s, random);
      case 'page': return new Page(ctx, shelf, out, s, random);
      case 'pen': return new Pen(ctx, shelf, out, s);
      case 'campfire': return new Campfire(ctx, shelf, out, s, random);
      case 'relay': return new Relay(ctx, shelf, out, s, random);
      case 'engine': return new Engine(ctx, shelf, out, s, this.home.holds(s));
      case 'answering': return new Answering(ctx, shelf, out, s, this.done);
      case 'nightradio': return new Nightradio(ctx, shelf, out, s, random, this.done);
      case 'line': return new Offhook(ctx, shelf, out, s);
      case 'benchradio': return new Benchradio(ctx, shelf, out, s, this.done);
      case 'babyphone': return new Babyphone(ctx, shelf, out, s, random, this.done);
      case 'tape': return new Tape(ctx, shelf, out, s);
      case 'sleeper': return new Sleeper(ctx, shelf, out, s);
      case 'tap': return new Tap(ctx, shelf, out, s, random);
      case 'alarm': return new Alarm(ctx, shelf, out, s, random);
    }
  }

  /** `cover` as in Sound.update; `keen` is what quiet has done to the ears, 1 for nothing; `busy` while something passes over. */
  update(who: Listener, cover: number, keen: number, now: number, gust: number, busy = false): void {
    const { ctx, world, mains, playing } = this;
    // Deep among the trees nothing is left; towards their end it comes back.
    const through = 1 - 0.97 * smooth(0.5, 0.95, cover);
    const all = world.sources.filter((s) => KINDS[s.kind]).map((s) => ({ s, at: bearing(s, who, world.tile) }));
    const wanted = new Set<Source>();
    for (const [kind, [reach, most]] of Object.entries(KINDS) as [Kind, [number, number]][]) {
      // Whatever plays already is let go a little later than it would be taken up.
      const row = NEEDS[kind];
      if (row && RARE.includes(row) && all.some(({ s, at }) => s.kind === kind && at.d < reach + COMES)) { this.shelf.want(ctx, row); if (kind === 'band') this.shelf.want(ctx, 'tails'); }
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
      place.update({ now, at: this.home.seen(s, at, who), up, keen, through, gust, home: this.home.of(s), moves: who.speed > 0.4 });
    }
    for (const e of this.events) e.place.update({ now, at: this.home.seen(e.source, bearing(e.source, who, world.tile), who), up: 1, keen, through, gust, home: this.home.of(e.source) });
    for (const e of this.events) if (now > e.place.until) { e.place.stop(); this.home.forget(e.source); }
    this.events = this.events.filter((e) => now <= e.place.until);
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
    this.caller?.light(now);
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
