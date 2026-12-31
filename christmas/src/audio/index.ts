import type { Step, Walker } from '../core/walker';
import type { Rolling } from './engine';
import { Mains, type Volts } from './mains';
import { Music } from './music';
import type { World } from './neighborhood';
import { AMBIENCE, LATER, MUSIC, Shelf } from './shelf';
import { type Listener, Soundscape } from './soundscape';
import type { Surface, Underfoot } from './steps';

export { heard } from './heard';
export type { World } from './neighborhood';
export type { Kind, Source } from './place';
export type { Surface, Underfoot } from './steps';
export type { Lot } from './stories';

/** Seconds without the pointer before the sound goes to sleep; and in how many power cuts the payphone rings, after the first one it can be heard in. */
const PATIENCE = 45, AGAIN = 0.28;

/**
 * The page's sound. It wakes on the click that takes the pointer, because browsers allow no sound before one, and sleeps while
 * the tab is hidden or the pointer has long been let go. M turns the music on and off.
 */
export class Sound {
  private shelf = new Shelf();
  private ctx: AudioContext | null = null;
  private scape: Soundscape | null = null;
  private listener: Listener = { x: 0, y: 1.6, z: 0, yaw: 0, pitch: 0, speed: 0, breaths: 0, effort: 0, breathing: 0.2, depth: 0 };
  private wants = false;
  private mains: Mains;
  private hall: Promise<void> | null = null;
  private sleep = 0;
  /** What was said before there was anything to say it to. */
  private taping = false;
  private lamp = false;
  private within = 0;
  /** Every visit has its own order of small things. */
  private walk = 1 + Math.floor(1e6 * Math.random());
  private startles = false;
  /** When what flies over is nearest, by the page's clock. */
  private passes = Infinity;
  /** Whether the payphone has rung in this visit. */
  private rang = false;
  private events = new AbortController();

  constructor(private element: HTMLElement, private world: World) {
    this.mains = new Mains([...new Set(world.sources.map((s) => s.circuit))]);
    const { signal } = this.events;
    this.shelf.fetch(AMBIENCE);
    element.addEventListener('click', () => this.wake(), { signal });
    document.addEventListener('keydown', (e) => {
      if (e.code !== 'KeyM' || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
      this.wants = !this.wants;
      this.wake();
      void this.music();
    }, { signal });
    document.addEventListener('visibilitychange', () => { if (document.hidden) this.rest(0.4); else if (this.held) this.wake(); }, { signal });
    document.addEventListener('pointerlockchange', () => {
      clearTimeout(this.sleep);
      if (this.held) this.wake(); else this.sleep = window.setTimeout(() => this.rest(4), PATIENCE * 1000);
    }, { signal });
  }

  private get held(): boolean { return document.pointerLockElement === this.element; }

  private wake(): void {
    clearTimeout(this.sleep);
    if (!this.held) this.sleep = window.setTimeout(() => this.rest(4), PATIENCE * 1000);
    if (!this.ctx) { this.ctx = new AudioContext({ latencyHint: 'interactive' }); void this.open(this.ctx); }
    void this.ctx.resume();
    this.scape?.fade(1, 2.5);
  }

  /** Fades out, then stops the clock altogether. */
  private rest(seconds: number): void {
    clearTimeout(this.sleep);
    if (!this.ctx) return;
    this.scape?.fade(0, seconds);
    this.sleep = window.setTimeout(() => { void this.ctx?.suspend(); }, seconds * 1000);
  }

  private async open(ctx: AudioContext): Promise<void> {
    try {
      await this.shelf.decode(ctx, AMBIENCE);
      if (this.ctx !== ctx) return;
      const scape = new Soundscape(ctx, this.shelf, this.world, this.mains);
      scape.out.gain.value = 0;
      scape.fade(1, 4);
      scape.camcorder.hold(this.taping, true);
      scape.home.within = this.within;
      if (this.lamp) scape.lamp(true, false);
      this.scape = scape;
      if (this.wants) await this.music();
    } catch (e) { console.error('No sound:', e); return; }
    // One after the other, behind what already plays. Whatever is missing is not heard, and nothing else suffers.
    for (const row of LATER) { if (this.ctx !== ctx) return; await this.shelf.decode(ctx, [row]).catch((e: unknown) => console.error('A sound is missing:', e)); }
  }

  private async music(): Promise<void> {
    const { ctx, scape } = this;
    if (!ctx || !scape) return;
    try {
      if (this.wants) await Promise.all([this.shelf.decode(ctx, MUSIC), (this.hall ??= Music.prepare(ctx))]);
      // It may have been turned off again while loading.
      scape.play(this.wants);
    } catch (e) { this.wants = false; this.hall = null; console.error('No music:', e); }
  }

  private get running(): boolean { return this.ctx?.state === 'running'; }

  /** A foot lands. `surface` is the floor it lands on, indoors; `underfoot` only matters for snow. */
  step(s: Step, underfoot: Underfoot, surface: Surface = 'snow'): void { if (this.running) this.scape?.step(s, underfoot, this.listener, surface); }

  /** The camcorder is taken up, or put down. May be called at any time and as often as one likes; whoever starts with it in the hand calls it once at the start. */
  camcorder(on: boolean): void { if (on === this.taping) return; this.taping = on; this.scape?.camcorder.hold(on, !this.running); }

  /** Every frame: how fast the zoom motor turns, outward (nearer) positive, -1 to 1. 0 when still. */
  zoom(speed: number): void { if (this.running) this.scape?.camcorder.zoom(speed); }

  /** The switch of the camcorder's lamp, on or off, as the hand has it; while it burns its bulb hisses, for whoever stands quite still. */
  click(on: boolean): void { this.lamp = on; if (this.running) this.scape?.lamp(on, true); }
  /** Every frame: where the signalman's engine is, and how fast it goes, 0 to 1; or nothing while it is not there. */
  engine(at: Rolling | null): void { if (this.running) this.scape?.rolls(at); }
  /** The lens strikes the end of its travel: -1 the wide one, 1 the long one. */
  zoomEnd(which: -1 | 1): void { if (this.running) this.scape?.camcorder.zoomEnd(which); }

  /** Every frame: how hard the autofocus is searching, 0 to 1. */
  focus(amount: number): void { if (this.running) this.scape?.camcorder.focus(amount); }

  /** Every frame: 0 outside, 1 fully inside the house one can walk into, and between on the threshold. */
  inside(how: number): void { this.within = how; if (this.scape) this.scape.home.within = how; }

  /** The power goes: call it at the very moment. Every circuit is silent until `back` names it, or `mains` is seen to bring it up from nothing. */
  cut(): void { this.startles = true; this.mains.cut(); if (this.running && this.scape?.cut(this.listener, !this.rang || Math.random() < AGAIN)) this.rang = true; }

  /** True while somebody rings the payphone in the dark, or is about to: until then no house should have its light back. Never without sound. */
  get calling(): boolean { return this.running && !!this.scape?.calling; }

  /** One circuit has power again. */
  back(circuit: number): void { if (!this.mains.back(circuit)) return; if (this.running) this.scape?.back(circuit, this.listener); else this.scape?.hush(); }

  /** A visitor has done something that a house answers to (world/deeds.ts): its name in that house. `been`: stood at its door for the first time. */
  deed(house: string, name: string): void { if (this.running) this.scape?.deed(house, name); }

  /** Something passes very high up and far off for so many seconds. `from` is the side it comes from, counted as the walker's yaw is, or a place it comes over. */
  bells(from: number | { x: number; z: number }, seconds: number): void { this.passes = performance.now() + 500 * seconds - 800; if (this.running) this.scape?.bells(from, seconds, this.listener); }

  /** Whether the bell could strike this very moment. */
  get tolls(): boolean { return this.running && !!this.scape?.tolls; }
  /** Midnight strikes in the next town, once: twelve strokes in 42 seconds, and the last rings for twenty more. `from` is where it lies, counted as yaw is; it has a place of its own without. Best when nobody is `calling`. */
  twelve(from?: number): void { if (this.running) this.scape?.twelve(from); }

  /**
   * Call every frame, before the steps of the next one. `gust` is the wind against its mean, about 0.3 to 1.7. `cover` is 0 in the open street and 1
   * deep in the woods. `mains` says how far a circuit is up, 0 to 1.
   */
  update(walker: Walker, gust: number, underfoot: Underfoot, cover: number, mains: Volts): void {
    const { listener: l } = this, { position: p, velocity: v } = walker;
    l.x = p.x; l.y = p.y + 1.62; l.z = p.z; l.yaw = walker.yaw; l.pitch = walker.pitch; l.speed = Math.hypot(v.x, v.z);
    l.breaths = walker.body.breaths; l.effort = walker.body.effort;
    l.breathing = walker.body.breathing; l.depth = walker.body.depth(); l.air = walker.body.breath.now;
    // It is warm in there, and whoever is startled holds his breath.
    const { breath } = walker.body;
    breath.warm = this.within; breath.seed = this.walk;
    if (this.startles || performance.now() > this.passes) { breath.startle(); this.startles = false; this.passes = Infinity; }
    if (this.running && this.scape) this.scape.update(l, { gust, underfoot, cover, volts: mains }); else this.mains.update(mains);
  }

  dispose(): void {
    this.events.abort();
    clearTimeout(this.sleep);
    this.scape?.stop();
    void this.ctx?.close();
    this.ctx = this.scape = null;
  }
}
