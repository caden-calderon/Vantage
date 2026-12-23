import type { Step } from '../core/walker';
import { Air } from './air';
import { Body } from './body';
import { Hum, type Lamps } from './lamps';
import { type Lean, Leaning } from './lean';
import { Music } from './music';
import { Dial, type Shelf, clamp, db } from './shelf';
import { Steps } from './steps';
import { toll } from './bell';
import { Thunder } from './thunder';

/** Whose ears these are: where they stand, which way they face, how fast they go. */
export interface Listener { x: number; y: number; z: number; yaw: number; pitch: number; speed: number;
  /** Breaths so far, drawn in up to Gait.INHALE of each, and how hard they come, 0 to 1: the same that fogs in front of the eyes. */
  breaths: number; effort: number;
  /** Breaths a second, and how deep the present one is, 0 to 1. */
  breathing: number; depth: number;
}

/** Seconds between adjustments of what sounds all the time. */
const TICK = 1 / 15;

/** Everything heard on the bridge, on any audio context: the page's, or the one scripts/listen.mjs renders to a file. */
export class Soundscape {
  readonly out: GainNode;
  /** The place: air and lamps. */
  readonly world: GainNode;
  /** The visitor: boots, coat, breath. */
  readonly near: GainNode;
  private steps: Steps;
  private air: Air;
  private hum: Hum;
  private body: Body;
  private music: Music;
  private storm: Thunder;
  private leaning = new Leaning();
  private ducks: Dial[];
  private due = 0;

  constructor(private ctx: BaseAudioContext, shelf: Shelf, lamps: Lamps, private random: () => number = Math.random) {
    const bus = () => { const g = ctx.createGain(); g.connect(this.out); return g; };
    this.out = ctx.createGain();
    this.out.connect(ctx.destination);
    this.world = bus(); this.near = bus();
    this.steps = new Steps(ctx, shelf, this.near, random);
    this.body = new Body(ctx, shelf, this.near, random);
    this.air = new Air(ctx, shelf, this.world, random);
    this.hum = new Hum(ctx, this.world, lamps);
    this.music = new Music(ctx, shelf, this.out, random);
    this.storm = new Thunder(ctx, shelf, this.world, random);
    this.ducks = [new Dial(this.world.gain, 1.6), new Dial(this.near.gain, 1.6)];
  }

  step(s: Step, who: Listener): void {
    this.steps.land(s, who);
    this.body.swing(s.left, who.speed);
  }

  /** Thunder, from now on: whoever saw the flash waits for the sound to arrive. Metres off, 800 to 5000; the way it lies, counted as yaw is; its strength, 1 for an ordinary one. */
  toll(bearing: number, key: number, who: Listener): void { toll(this.ctx, this.world, who, bearing, key, this.random); }

  thunder(distance: number, bearing: number, power: number): void { this.storm.roll(distance, bearing, power); }

  /** Leans the sound towards the mood of a place; see Lean. */
  lean(to: Partial<Lean>): void { this.leaning.to(to); }

  /** Someone else's step. */
  follow(s: { x: number; z: number }, who: Listener): void { this.steps.follow(s, who); }

  /** Call every frame. `gust` is the wind now against its mean in this place: about 0.3 to 1.7, whatever the mood's own wind. */
  update(who: Listener, gust: number): void {
    const now = this.ctx.currentTime;
    this.steps.update(who);
    if (now < this.due) return;
    this.due = now + TICK;
    this.leaning.update(TICK);
    const lean = this.leaning.now;
    this.air.update(who, gust, lean, now);
    this.hum.update(who, lean, now);
    this.body.update(who);
    this.storm.update(who, now);
    this.music.update(now, lean, this.leaning.goal.key);
    this.ducks[0].set(this.music.on ? db(-3.5) : 1, now);
    this.ducks[1].set(this.music.on ? db(-1.5) : 1, now);
  }

  /** The music's recordings must be decoded, and Music.prepare done, before it is first turned on. */
  play(on: boolean): void { this.music.play(on); }

  /** Up from silence, or down to it, over so many seconds. */
  fade(to: 0 | 1, seconds: number): void {
    const { gain } = this.out, now = this.ctx.currentTime;
    gain.cancelAndHoldAtTime?.(now);
    gain.setTargetAtTime(clamp(to), now, seconds / 5);
  }

  stop(): void { this.air.stop(); this.hum.stop(); this.music.stop(); this.out.disconnect(); }
}
