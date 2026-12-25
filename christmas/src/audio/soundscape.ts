import type { Step } from '../core/walker';
import { Air } from './air';
import { Body } from './body';
import { Camcorder } from './camcorder';
import { Flight, Horn, Midnight } from './far';
import { Home } from './home';
import type { Mains, Volts } from './mains';
import { type Mood, Music } from './music';
import { Neighborhood, type World } from './neighborhood';
import { bearing, round } from './place';
import { Dial, type Shelf, clamp, db, smooth } from './shelf';
import { Steps, type Surface, type Underfoot } from './steps';
import { openTo, told } from './stories';

/** Whose ears these are: where they stand, which way they face, how fast they go. */
export interface Listener { x: number; y: number; z: number; yaw: number; pitch: number; speed: number;
  /** Breaths so far, drawn in up to Gait.INHALE of each, and how hard they come, 0 to 1: the same that fogs in front of the eyes. */
  breaths: number; effort: number;
  /** Breaths a second, and how deep the present one is, 0 to 1. */
  breathing: number; depth: number;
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
    const ears = this.camcorder.input, lots = place.lots ?? [], { sources, home } = told(place.sources, lots, place.open, place.things);
    this.place = place = { ...place, sources };
    this.world = ctx.createGain(); this.near = ctx.createGain();
    this.near.connect(ears);
    // The world goes through the walls of the house, which are only there once one is inside.
    this.home = new Home(ctx, shelf, ears, this.near, this.world, home, lots.flatMap((l) => { const h = openTo(l, place.open); return h ? [[l, h]] : []; }), place.tile, random);
    this.snow = ctx.createGain();
    this.snow.connect(this.world);
    this.steps = new Steps(ctx, shelf, this.near, random);
    this.body = new Body(ctx, shelf, this.near, random);
    this.air = new Air(ctx, shelf, this.snow, place.tile, random);
    this.houses = new Neighborhood(ctx, shelf, this.world, place, mains, random, this.home);
    this.horn = new Horn(ctx, shelf, this.world, random);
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
    this.body.swing(s.left, who.speed);
  }

  /** Whether somebody rings the payphone in the dark, or is about to: until that is over nobody should have light again. */
  get calling(): boolean { return this.houses.calling; }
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

  bells(from: number | { x: number; z: number }, seconds: number, who: Listener): void { this.flights.push(new Flight(this.ctx, this.shelf, this.world, who, from, seconds, this.place.tile, this.random)); }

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
    this.body.update(who);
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

  stop(): void { this.air.stop(); this.houses.stop(); this.horn.stop(); for (const f of this.flights) f.stop(); this.midnight?.stop(); this.home.stop(); this.music.stop(); this.tune.gain.disconnect(); this.camcorder.stop(); this.out.disconnect(); }
}
