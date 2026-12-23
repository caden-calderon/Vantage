import type { Step, Walker } from '../core/walker';
import type { Lamps } from './lamps';
import { Music } from './music';
import { AMBIENCE, MUSIC, Shelf } from './shelf';
import { type Listener, Soundscape } from './soundscape';

/** Seconds without the pointer before the sound goes to sleep. */
const PATIENCE = 45;

/**
 * The page's sound. It wakes on the click that takes the pointer, because browsers allow no sound before one, and sleeps while
 * the tab is hidden or the pointer has long been let go. M turns the music on and off.
 */
export class Sound {
  private shelf = new Shelf();
  private ctx: AudioContext | null = null;
  private scape: Soundscape | null = null;
  private listener: Listener = { x: 0, y: 1.6, z: 0, yaw: 0, pitch: 0, speed: 0, breaths: 0, effort: 0 };
  private wants = false;
  private hall: Promise<void> | null = null;
  private sleep = 0;
  private events = new AbortController();

  constructor(private element: HTMLElement, private lamps: Lamps) {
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
      const scape = new Soundscape(ctx, this.shelf, this.lamps);
      scape.out.gain.value = 0;
      scape.fade(1, 4);
      this.scape = scape;
      if (this.wants) await this.music();
    } catch (e) { console.error('No sound:', e); }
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

  step(s: Step): void { if (this.ctx?.state === 'running') this.scape?.step(s, this.listener); }

  /** Call every frame, before the steps of the next one. `gust` is the wind now against its mean. */
  update(walker: Walker, gust: number): void {
    const { listener: l } = this, { position: p, velocity: v } = walker;
    l.x = p.x; l.y = 1.62; l.z = p.z; l.yaw = walker.yaw; l.pitch = walker.pitch; l.speed = Math.hypot(v.x, v.z);
    l.breaths = walker.body.breaths; l.effort = walker.body.effort;
    if (this.ctx?.state === 'running') this.scape?.update(l, gust);
  }

  dispose(): void {
    this.events.abort();
    clearTimeout(this.sleep);
    this.scape?.stop();
    void this.ctx?.close();
    this.ctx = this.scape = null;
  }
}
