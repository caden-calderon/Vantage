import type { Step } from '../core/walker';
import { Air } from './air';
import { Body } from './body';
import { Camcorder } from './camcorder';
import { Horn, harness } from './far';
import { Home } from './home';
import type { Mains, Volts } from './mains';
import { type Mood, Music } from './music';
import { Neighborhood, type World } from './neighborhood';
import { bearing } from './place';
import { Dial, type Shelf, clamp, db, smooth } from './shelf';
import { Steps, type Surface, type Underfoot } from './steps';
import { OPEN, told } from './stories';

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
  private music: Music;
  /** The house one can walk into, and the camcorder, through which all of it goes while it is held. */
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
    const ears = this.camcorder.input, lots = place.lots ?? [], { sources, home } = told(place.sources, lots);
    this.place = place = { ...place, sources };
    this.world = ctx.createGain(); this.near = ctx.createGain();
    this.near.connect(ears);
    // The world goes through the walls of the house, which are only there once one is inside.
    this.home = new Home(ctx, shelf, ears, this.near, this.world, lots.find((l) => l.name === OPEN), place.tile, random);
    this.snow = ctx.createGain();
    this.snow.connect(this.world);
    this.steps = new Steps(ctx, shelf, this.near, random);
    this.body = new Body(ctx, shelf, this.near, random);
    this.air = new Air(ctx, shelf, this.snow, place.tile, random);
    this.houses = new Neighborhood(ctx, shelf, this.world, place, mains, random, this.home, home);
    this.horn = new Horn(ctx, shelf, this.world, random);
    this.music = new Music(ctx, shelf, ears, random);
    this.ducks = [this.world, this.near, this.home.input].map((b) => new Dial(b.gain, 1.6));
    // The toy train runs round under the great tree.
    this.tree = place.sources.find((s) => s.kind === 'train') ?? { x: 0, y: 0, z: 0 };
    if (mains.dark) this.music.cut();
  }

  step(s: Step, under: Underfoot, who: Listener, surface: Surface = 'snow'): void {
    this.steps.land(s, under, who, surface);
    this.body.swing(s.left, who.speed);
  }

  /** The power goes, this instant. */
  cut(who: Listener): void {
    this.houses.cut(who, this.ctx.currentTime);
    this.air.hold();
    this.music.cut();
    this.lit = 0;
    this.due = 0;
  }

  back(circuit: number, who: Listener): void { this.houses.back(circuit, who, this.keen, this.ctx.currentTime); }

  bells(from: number | { x: number; z: number }, seconds: number, who: Listener): void { harness(this.ctx, this.shelf, this.world, who, from, seconds, this.random); }

  /** A train now, and not when it is due. */
  train(): void { this.horn.pass(this.ctx.currentTime + 0.1); }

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
    this.air.update(who, gust, cover, this.keen, now, this.home.within);
    this.houses.update(who, cover, this.keen, now, gust);
    this.body.update(who);
    this.horn.update(who, mains.dark, now);
    if (mains.share < ENOUGH) this.lit = now;
    else if (now - this.lit > 4) this.music.back();
    this.music.update(now, this.mood(who, cover));
    const quiet = this.music.sounding;
    this.ducks[0].set(quiet ? db(-1.5) : 1, now);
    this.ducks[1].set(quiet ? db(-1) : 1, now);
    this.ducks[2].set(quiet ? db(-1.5) : 1, now);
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

  stop(): void { this.air.stop(); this.houses.stop(); this.horn.stop(); this.home.stop(); this.music.stop(); this.camcorder.stop(); this.out.disconnect(); }
}
