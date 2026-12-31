import type { Breathing } from '../core/lungs';
import type { Step } from '../core/walker';
import { Air } from './air';
import { Body } from './body';
import { Camcorder } from './camcorder';
import type { Rolling } from './engine';
import { Flight, Horn, Midnight } from './far';
import { known } from './floors';
import { Home } from './home';
import type { Mains, Volts } from './mains';
import { type Mood, Music } from './music';
import { Neighborhood, type World } from './neighborhood';
import { bearing, round } from './place';
import { loop } from './outdoors';
import { Deck, Dial, type Shelf, clamp, db, release, smooth } from './shelf';
import { Steps, type Surface, type Underfoot } from './steps';
import { told } from './stories';
import { Tuner } from './tuner';

/** Whose ears these are: where they stand, which way they face, how fast they go. */
export interface Listener { x: number; y: number; z: number; yaw: number; pitch: number; speed: number;
  /** Breaths so far, drawn in up to Gait.INHALE of each, and how hard they come, 0 to 1: the same that fogs in front of the eyes. */
  breaths: number; effort: number;
  /** Breaths a second, and how deep the present one is, 0 to 1. */
  breathing: number; depth: number;
  /** All there is to say of the present breath; without it, it is guessed from the effort. */
  air?: Breathing;
}

/** What the page says of the present moment; see Sound.update. */
export interface Moment { gust: number; underfoot: Underfoot; cover: number; volts: Volts }

/** Seconds between adjustments of what sounds all the time. */
const TICK = 1 / 15;
/** Seconds in which ears grow used to quiet, and in which they lose it again. */
const OPENING = 7, CLOSING = 2.5;
/** Share of the neighborhood that must have light again before there is music. */
const ENOUGH = 0.6;

/** Everything heard in the neighborhood, on any audio context: the page's, or the one scripts/listen.mjs renders to a file. */
export class Soundscape {
  readonly out: GainNode;
  /** The place: snow, trees, houses. */
  readonly world: GainNode;
  /** Of that, the snow and the wind. */
  readonly snow: GainNode;
  /** The visitor: boots, coat, breath. */
  readonly near: GainNode;
  private steps: Steps;
  private air: Air;
  private body: Body;
  private houses: Neighborhood;
  private horn: Horn;
  /** What is passing over just now. */
  private flights: Flight[] = [];
  /** The laughs of whoever drives it, none twice running. */
  private laughs: Deck<number>;
  private midnight: Midnight | null = null;
  /** The music, which stands back a little for a bell. */
  private tune: { gain: GainNode; dial: Dial };
  private music: Music;
  /** The houses one can walk into, and the camcorder, through which all of it goes while it is held. */
  readonly home: Home;
  readonly camcorder: Camcorder;
  private ducks: Dial[];
  private due = 0;
  private keen = 1;
  private tree: { x: number; y: number; z: number };
  private lit = 0;

  constructor(private ctx: BaseAudioContext, private shelf: Shelf, private place: World, private mains: Mains, private random: () => number = Math.random) {
    this.out = ctx.createGain();
    this.out.connect(ctx.destination);
    this.camcorder = new Camcorder(ctx, shelf, this.out, random);
    const ears = this.camcorder.input, lots = place.lots ?? [], houses = known(lots, place.open, place.floors), { sources, home } = told(place.sources, lots, houses, place.things);
    this.place = place = { ...place, sources, houses };
    this.world = ctx.createGain(); this.near = ctx.createGain();
    this.near.connect(ears);
    // The world goes through the walls of the house, which are only there once one is inside.
    this.home = new Home(ctx, shelf, ears, this.near, this.world, home, lots.flatMap((l) => { const h = houses.get(l.name); return h ? [[l, h]] : []; }), place.tile, random, this.camcorder.clear);
    this.snow = ctx.createGain();
    this.snow.connect(this.world);
    this.steps = new Steps(ctx, shelf, this.near, random);
    this.body = new Body(ctx, shelf, this.near, random);
    this.air = new Air(ctx, shelf, this.snow, place.tile, random);
    this.houses = new Neighborhood(ctx, shelf, this.world, place, mains, random, this.home);
    this.horn = new Horn(ctx, shelf, this.world, random);
    this.laughs = new Deck(shelf.cuts('call').flatMap((c, i) => (c.what === 'near' ? [i] : [])), random);
    const tune = ctx.createGain();
    tune.connect(ears);
    this.tune = { gain: tune, dial: new Dial(tune.gain, 1.2) };
    this.music = new Music(ctx, shelf, tune, random);
    this.ducks = [this.world, this.near, this.home.input].map((b) => new Dial(b.gain, 1.6));
    // The toy train runs round under the great tree.
    this.tree = place.sources.find((s) => s.kind === 'train') ?? { x: 0, y: 0, z: 0 };
    if (mains.dark) this.music.cut();
  }

  step(s: Step, under: Underfoot, who: Listener, surface: Surface = 'snow'): void {
    // Feet stand wider than a floor's edge: beside a wall one of them would come down on nothing, which out of doors is snow.
    if (surface === 'snow' && this.home.within > 0.6) surface = this.home.floor(s.x, s.z);
    this.steps.land(s, under, who, surface, surface === 'snow' ? null : this.home.tread(s.x, s.z));
    if (surface !== 'snow') Tuner.trod = clamp(0.45 + 0.4 * who.speed);
    this.body.swing(s.left, who.speed);
  }

  /** Whether somebody rings the payphone in the dark, or is about to: until that is over nobody should have light again. */
  get calling(): boolean { return this.houses.calling; }
  /** What a visitor has done in a house; each of its sounds that waited for that hears of it. */
  deed(house: string, name: string): void { this.houses.deed(house, name); }
  rolls(at: Rolling | null): void { this.houses.rolls(at); }

  private halogen: { node: AudioBufferSourceNode; filter: BiquadFilterNode; gain: GainNode; dial: Dial } | null = null;
  /** The camcorder's lamp: its switch, and the bulb. */
  lamp(on: boolean, heard: boolean): void {
    const { ctx, shelf } = this, now = ctx.currentTime;
    if (heard && shelf.has('yard')) {
      const cut = shelf.cuts('yard').find((c) => c.what === (on ? 'on' : 'off'))!, node = shelf.source(ctx, 'yard'), gain = ctx.createGain();
      gain.gain.value = db(-17); node.connect(gain).connect(this.near); release(node, gain); node.start(now, cut.at, cut.for);
    } else if (heard) this.camcorder.zoomEnd(1);
    if (on && !this.halogen && shelf.has('static')) {
      const node = loop(ctx, shelf, 'static', 1.7, 0.4), filter = ctx.createBiquadFilter(), gain = ctx.createGain();
      filter.type = 'highpass'; filter.frequency.value = 5200; gain.gain.value = 0;
      node.connect(filter).connect(gain).connect(this.near);
      this.halogen = { node, filter, gain, dial: new Dial(gain.gain, 0.9) }; this.halogen.dial.set(0, now);
    } else if (!on && this.halogen) { const { node, filter, gain } = this.halogen; gain.gain.setTargetAtTime(0, now, 0.05); release(node, filter, gain); node.stop(now + 0.4); this.halogen = null; }
  }
  hush(): void { this.houses.hush(this.ctx.currentTime); }

  /** The power goes, this instant. With `call` the payphone will ring in the dark, if it can be heard from here; says whether it will. */
  cut(who: Listener, call = false): boolean {
    const rings = this.houses.cut(who, this.ctx.currentTime, call);
    this.air.hold();
    this.music.cut();
    this.lit = 0;
    this.due = 0;
    return rings;
  }

  back(circuit: number, who: Listener): void { this.houses.back(circuit, who, this.keen, this.ctx.currentTime); }

  bells(from: number | { x: number; z: number }, seconds: number, who: Listener): void { this.flights.push(new Flight(this.ctx, this.shelf, this.world, who, from, seconds, this.place.tile, this.random, this.laughs)); }

  /** A train now, and not when it is due. */
  train(): void { this.horn.pass(this.ctx.currentTime + 0.1); }

  get tolls(): boolean { return this.shelf.has('toll'); }
  /** Midnight strikes in the next town, `from` there, counted as yaw is, or from where it lies. No train comes meanwhile, and whoever was about to ring the payphone does not. */
  twelve(from?: number): void {
    if (this.midnight || !this.shelf.has('toll')) return;
    const now = this.ctx.currentTime;
    this.midnight = new Midnight(this.ctx, this.shelf, this.world, from, this.random);
    this.horn.wait(this.midnight.struck + 40);
    this.houses.hush(now);
  }

  /** Call every frame. */
  update(who: Listener, { gust, underfoot, cover, volts }: Moment): void {
    const now = this.ctx.currentTime, { mains } = this;
    this.steps.update(who, underfoot);
    // The street lamps only flicker up; a house whose return nobody announced is announced here.
    for (const c of mains.update(volts)) if (this.place.sources.some((s) => s.circuit === c && s.kind !== 'hum')) this.back(c, who);
    this.camcorder.update(now);
    if (now < this.due) return;
    this.due = now + TICK;
    this.home.update(who, now);
    // Where there is less to hear one hears more: among the trees, and most of all in the dark.
    const goal = 1 + 0.75 * smooth(0.2, 0.7, cover) + 0.8 * (1 - mains.share), moving = 1 - 0.4 * clamp(who.speed / 2.7);
    this.keen += (1 + (goal - 1) * moving - this.keen) * (1 - Math.exp(-TICK / (goal > this.keen ? OPENING : CLOSING)));
    const deep = smooth(0.8, 1, cover) * this.deep(who);
    this.air.update(who, gust, cover, this.keen, now, this.home.within, deep);
    this.houses.update(who, cover, this.keen, now, gust, this.flights.some((f) => f.heard(now)));
    this.body.update(who, this.home.within);
    this.halogen?.dial.set(db(-24) * smooth(0.5, 0.05, who.speed) * smooth(1, 1.6, this.keen + 0.7 * this.home.within), now);
    this.horn.update(who, mains.dark, now);
    this.flights = this.flights.filter((f) => f.update(who, now) || f.stop());
    if (this.midnight && !this.midnight.update(who, cover, now)) { this.midnight.stop(); this.midnight = null; }
    this.tune.dial.set(this.midnight && now < this.midnight.struck + 4 ? db(-4) : 1, now);
    if (mains.share < ENOUGH) this.lit = now;
    else if (now - this.lit > 4) this.music.back();
    this.music.update(now, this.mood(who, cover));
    const quiet = this.music.sounding;
    this.ducks[0].set(quiet ? db(-1.5) : 1, now);
    // In the middle of the woods nothing is left to listen to but oneself.
    this.ducks[1].set((quiet ? db(-1) : 1) * db(2 * deep), now);
    this.ducks[2].set(quiet ? db(-1.5) : 1, now);
  }

  /** 0 up to the trees behind the gardens, 1 in the middle of the woods, a hundred steps from anybody's back door. */
  private deep(who: Listener): number {
    const { lots = [], tile } = this.place;
    return lots.length ? smooth(32, 60, lots.reduce((near, l) => Math.min(near, Math.hypot(round(l.x - who.x, tile[0]), round(l.z - who.z, tile[1]))), 1e9)) : 0;
  }

  private mood(who: Listener, cover: number): Mood {
    return { tree: smooth(34, 6, bearing(this.tree, who, this.place.tile).flat), woods: smooth(0.25, 0.8, cover) };
  }

  /** The music's recordings must be decoded, and Music.prepare done, before it is first turned on. */
  play(on: boolean): void { this.music.play(on); }

  /** Up from silence, or down to it, over so many seconds. */
  fade(to: 0 | 1, seconds: number): void {
    const { gain } = this.out, now = this.ctx.currentTime;
    gain.cancelAndHoldAtTime?.(now);
    gain.setTargetAtTime(clamp(to), now, seconds / 5);
  }

  stop(): void { this.air.stop(); this.houses.stop(); this.horn.stop(); for (const f of this.flights) f.stop(); this.midnight?.stop(); this.home.stop(); this.music.stop(); this.tune.gain.disconnect(); this.halogen?.node.stop(); this.camcorder.stop(); this.out.disconnect(); }
}
