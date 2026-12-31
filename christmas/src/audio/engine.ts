import { loop } from './outdoors';
import { type Air, Place, type Source, fall } from './place';
import { Dial, type Shelf, db, smooth } from './shelf';

/** Where the signalman's engine is, in the world's metres, and how fast it goes, 0 to 1. */
export interface Rolling { x: number; y: number; z: number; rolling: number }
/** Whether it is within his walls, and what lies under it: a shelf on brackets, a bridge with nothing under it but the hall, a trestle in the cold. */
export interface Under { indoors: boolean; bridge: number; trestle: number }

/** What each stretch of it is, among the recordings (tools/audio/rails.py): the same wheels three times over, note for note. */
const SHELF = 0, BRIDGE = 1, TRESTLE = 2;

/**
 * His train, S gauge, one to sixty-four: iron wheels as large as buttons on rails nailed to a board. It is carried by what it runs on: a shelf hums with it, the wooden bridge is a box with no bottom, and out of doors on the trestle it is
 * thin and dry. Without current it does not stop at once.
 */
export class Engine extends Place {
  private runs: { wheels: AudioBufferSourceNode; gain: GainNode; much: Dial; rate: Dial; on: number }[];
  private much: { gain: GainNode; dial: Dial };
  /** Told every frame, by whoever knows. */
  static now: (Rolling & Under) | null = null;
  /** While it is on its way to somewhere else, all at once. */
  static gone = false;
  private was = false;

  constructor(ctx: BaseAudioContext, shelf: Shelf, out: AudioNode, source: Source, private inner: boolean) {
    super(ctx, out, source, 16);
    this.mains = false;
    const gain = ctx.createGain(); gain.gain.value = 0; gain.connect(this.input);
    this.much = { gain, dial: new Dial(gain.gain, 0.12) };
    this.runs = (inner ? [SHELF, BRIDGE] : [TRESTLE]).map((on) => {
      const wheels = loop(ctx, shelf, 'rails', 1, 0.3, on), own = ctx.createGain();
      own.gain.value = on === BRIDGE ? 0 : 1; wheels.connect(own).connect(gain);
      return { wheels, gain: own, much: new Dial(own.gain, 0.15), rate: new Dial(wheels.playbackRate, 0.12), on };
    });
  }

  protected heard({ at, through, home }: Air) {
    const e = Engine.now, here = e && e.indoors === this.inner ? 1 : 0;
    if (!this.inner) return { loud: here * db(-9 + fall(at.d, 1, 17)) * through * (1 - 0.75 * (home?.within ?? 0)), near: 900 + 3200 * smooth(14, 1, at.d), far: 8000 };
    const { within = 0, ajar = 0, apart = 0, far: d = at.d } = home ?? {}, mix = Math.max(within, 0.55 * ajar), wall = db(-24 + fall(at.d, 3, 20)), room = db(-11 + fall(d, 0.9, 16) - 4.5 * apart);
    // From out of doors it is a purr in the wall.
    return { loud: here * (wall + (room - wall) * mix), near: 500 * (6.4 * 0.5 ** apart) ** mix, far: 9000 };
  }

  protected run({ now }: Air): void {
    const e = Engine.now, v = e?.rolling ?? 0;
    const rate = Math.max(0.12, (0.25 + 0.75 * v) * Math.min(1, v * 4 + 0.1)), bridge = e?.bridge ?? 0;
    for (const one of this.runs) { one.rate.set(rate, now); one.much.set(one.on === BRIDGE ? bridge * db(5) : one.on === SHELF ? 1 - bridge : 1, now); }
    const much = v > 0.01 && !Engine.gone ? v ** 0.6 : 0;
    if (Engine.gone !== this.was) { this.was = Engine.gone; this.much.dial.jump(much, now, 0.07); } else this.much.dial.set(much, now);
  }

  override stop(): void { for (const { wheels, gain } of this.runs) { wheels.stop(); wheels.disconnect(); gain.disconnect(); } this.much.gain.disconnect(); super.stop(); }
}
