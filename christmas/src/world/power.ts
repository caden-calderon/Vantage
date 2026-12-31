import { DataTexture, DataUtils, HalfFloatType, LinearFilter, RGBAFormat, RepeatWrapping, Vector3 } from 'three/webgpu';
import { uniform } from 'three/tsl';
import { seeded } from '../core/random';
import type { World } from './data';
import { D, W } from './layout';

/** Circuits: 1 to 13 are the houses, then the park, then the street lamps. 0 is nothing. */
export const MOST = 24;
/** Street lamps, each a circuit after the park's. */
const LAMPS = 5;
/** Seconds the first house may be kept waiting: long enough for a telephone to ring once or twice after what flew over is gone. Longer than that the dark is only dark. */
const LONGEST = 17;
/** The one bulb in the house whose people are away hangs on a timer: seconds it burns, and seconds it does not. */
const BURNS = 100, RESTS = 45;
/** Seconds of dark somebody who comes back in to it still gets. */
const RESTED = 8;
/** Seconds a sodium lamp stays dark before it strikes again, and how long it takes to come up. Really minutes; the walker is not kept that long. */
const RESTRIKE = 6, RUN_UP = 26, LULL = 7.5;

const mix = (a: number, b: number, t: number) => a + (b - a) * t, ease = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/**
 * The mains: how much voltage each circuit has, and what its lamps make of it. A hot wire answers in a hundredth of a second, so whatever is seen to swell or sink is the voltage itself. As it
 * drops, blue and green go first and red stays longest.
 */
export class Power {
  /** What the electric light on each four square metres has left, in colour; alpha the sodium lamps'. */
  readonly mains: DataTexture;
  readonly sodium = uniform(new Vector3(1, 0.26, 0));
  /** By circuit: colour of what is left of its light, and in w how far up it is. In a picture 1 texel high. */
  readonly circuits: DataTexture;
  /** 0 to 1, by circuit. */
  readonly up = new Float32Array(MOST).fill(1);
/** While somebody's telephone rings out there, nobody has found the fault yet: the first house waits. */
  held = false;
  private waited = 0;
  onCut: () => void = () => {};
  onBack: (circuit: number) => void = () => {};
  /** Some seconds into the dark, on the scene's own clock: when one might look up. */
  onLull: () => void = () => {};
  /** How many circuits are houses. */
  readonly houses: number;
  private park: number;
  private shares: Uint8Array;
  private since = -1;
  /** Where the bulb on the timer is in its round. */
  timer = 0;
  private readonly timed: number;
  private back = new Float32Array(MOST);
  private waver = new Float32Array(MOST);
  private told = new Set<number>();
  private colour = new Float32Array(MOST * 4).fill(1);
  /** What was last sent to the card. */
  private sent = new Float32Array(MOST * 4).fill(-1);

  constructor(world: World) {
    this.houses = world.head.lots.length;
    this.park = this.houses + 1;
    this.timed = world.head.lots.findIndex((l) => l.name === 'dark') + 1;
    this.shares = world.crate.get<Uint8Array>('shares');
    const make = (w: number, h: number) => { const t = new DataTexture(new Uint16Array(w * h * 4).fill(DataUtils.toHalfFloat(1)), w, h, RGBAFormat, HalfFloatType); t.wrapS = t.wrapT = RepeatWrapping; t.needsUpdate = true; return t; };
    this.mains = make(W / 2, D / 2);
    this.mains.minFilter = this.mains.magFilter = LinearFilter;
    this.circuits = make(MOST, 1);
  }

  get dark(): boolean { return this.since >= 0; }

  /** The timer's switch falls now, if its bulb has burnt for a little: it goes by the visitor's steps and not only by its clock. */
  tick(): void { if (this.timer > 12 && this.timer < BURNS) this.timer = BURNS; }

  /** Somebody has come in to the bulb while it was out: true once it burns, which it does as soon as it has rested long enough for what glows in there to be seen. Nobody is made to wait for the clock. */
  wake(): boolean {
    if (this.timer < BURNS) return true;
    if (this.timer - BURNS >= RESTED) this.timer = BURNS + RESTS - 1e-3;
    return false;
  }

  /** The whole street at once, and back house by house: one alone at first, then a few together, the great tree among the last. `haste` below 1 brings them sooner, `last` is a house that has to wait for all others. */
  cut(seed = 0, haste = 1, last = 0): void {
    if (this.since >= 0) return;
    this.since = this.waited = 0;
    this.told.clear();
    const rand = seeded(900 + seed), order = Array.from({ length: this.houses }, (_, i) => i + 1).sort(() => rand() - 0.5);
    if (last) order.push(...order.splice(order.indexOf(last), 1));
    let t = 21;
    order.forEach((c, i) => { this.back[c] = t; this.waver[c] = 0.5 + rand() * 1.4; t += i === 0 ? 4 : 0.4 + 2 * rand() * rand() + (i === 4 ? 1.6 : 0); });
    this.back[this.park] = t - 1.5; this.waver[this.park] = 2.4;
    // The street lamps hang on one feed, and strike together.
    for (let c = this.park + 1; c < MOST; c++) this.back[c] = this.back[order[5]];
    this.back[0] = 0;
    for (let c = 1; c < MOST; c++) this.back[c] *= haste;
    this.onCut();
  }

  /** Volts, 1 is what there should be. */
  private volts(c: number, t: number): number {
    if (t < 0.28) return t < 0.05 ? mix(1, 0.62, t / 0.05) : t < 0.16 ? mix(0.62, 0.86, (t - 0.05) / 0.11) : mix(0.86, 0, (t - 0.16) / 0.12);
    const s = t - this.back[c], w = this.waver[c];
    if (s < 0) return 0;
    if (s < 0.1) return s * 5.6;
    if (s < w) return 0.56 + 0.05 * Math.sin(s * 23 + c) * Math.sin(s * 7.1) + 0.1 * ease(0, w, s);
    return mix(0.9, 1, ease(w, w + 2.2, s));
  }

  update(dt: number): void {
    this.timer = (this.timer + dt) % (BURNS + RESTS);
    if (this.since < 0) { this.click(dt); return; }
    // Held, but not for ever, whatever happens out there.
    if (this.held && this.since >= 20 && this.waited < LONGEST) this.waited += dt; else this.since += dt;
    const t = this.since;
    if (t >= LULL && t - dt < LULL) this.onLull();
    let rest = 0;
    for (let c = 1; c < MOST; c++) {
      // One small tree hangs on nobody's wires, and goes on burning.
      if (c > this.park + LAMPS) continue;
      const lamp = c > this.park, o = c * 4;
      if (lamp) {
        // Dark, then a cold blue flicker, then sodium's yellow, then its old orange.
        const s = t - this.back[c] - RESTRIKE, run = s / RUN_UP, k = t < 0.2 ? 1 - t / 0.2 : s < 0 ? 0 : s < 2 ? 0.012 * (Math.sin(s * 31) > -0.3 ? 1 : 0.2) : mix(0.03, 1, ease(0.05, 1, run) ** 1.3);
        this.up[c] = this.colour[o + 3] = k;
        // The lens of each, in what its bulb is given as: see SODIUM in tools/pack.py.
        const h = this.sodium.value; this.colour[o] = k * h.x; this.colour[o + 1] = (k * h.y) / 0.26; this.colour[o + 2] = k * Math.max(1, h.z / 0.02);
        rest = Math.max(rest, this.back[c] + RESTRIKE + RUN_UP);
        if (c === this.park + 1) this.sodium.value.set(run < 0 && t > 0.2 ? 0.7 : 1, run < 0 && t > 0.2 ? 0.8 : mix(0.8, 0.26, ease(0.02, 0.6, run)) + (t <= 0.2 ? -0.54 : 0), run < 0 && t > 0.2 ? 1 : t <= 0.2 ? 0 : mix(0.9, 0, ease(0.02, 0.22, run)));
        continue;
      }
      // The bulb on a timer stays off through all of it if it was off.
      const v = c === this.timed && this.timer >= BURNS ? 0 : this.volts(c, t), x = v ** 0.38;
      // Light of a wire at x of its full heat, by what passes red, green and blue glass.
      const at = (wave: number) => (x < 0.3 ? 0 : Math.exp((14388 / (wave * 2450)) * (1 - 1 / x)));
      this.colour[o] = at(0.62); this.colour[o + 1] = at(0.545); this.colour[o + 2] = at(0.46);
      this.up[c] = this.colour[o + 3] = v;
      if (t > this.back[c] && !this.told.has(c)) { this.told.add(c); this.onBack(c); }
      rest = Math.max(rest, this.back[c] + this.waver[c] + 2.5);
    }
    // Light too faint to belong to anyone goes with the street as a whole.
    for (let k = 0; k < 4; k++) { let sum = 0; for (let c = 1; c <= this.houses; c++) sum += this.colour[c * 4 + k]; this.colour[k] = sum / this.houses; }
    if (t > rest) { this.since = -1; this.up.fill(1); this.colour.fill(1); this.sodium.value.set(1, 0.26, 0); }
    this.write();
  }

  /** A click, and a wire that takes a tenth of a second over it. */
  private click(dt: number): void {
    const c = this.timed, on = this.timer < BURNS ? 1 : 0, was = this.up[c];
    if (!c || was === on) return;
    const v = on ? Math.min(1, was + dt / 0.12) : Math.max(0, was - dt / 0.16);
    this.up[c] = v; this.colour[c * 4] = v; this.colour[c * 4 + 1] = v ** 1.5; this.colour[c * 4 + 2] = v ** 2.2; this.colour[c * 4 + 3] = v;
    this.write();
  }

  private write(): void {
    // Nothing changes for most of a dark street, and pictures are dear to send.
    if (this.sent.every((x, i) => Math.abs(x - this.colour[i]) < 0.004)) return;
    this.sent.set(this.colour);
    const half = DataUtils.toHalfFloat, c = this.colour, own = this.circuits.image.data as unknown as Uint16Array, out = this.mains.image.data as unknown as Uint16Array, s = this.shares;
    for (let i = 0; i < c.length; i++) own[i] = half(c[i]);
    this.circuits.needsUpdate = true;
    let lamps = 0, n = 0;
    for (let k = this.park + 1; k <= this.park + LAMPS; k++) { lamps += c[k * 4 + 3]; n++; }
    const sodium = half(lamps / n);
    for (let z = 0, i = 0; z < D; z += 2) for (let x = 0; x < W; x += 2, i += 4) {
      const a = (z * W + x) * 3, p = s[a] * 4, q = s[a + 1] * 4, f = s[a + 2] / 255;
      for (let k = 0; k < 3; k++) out[i + k] = half(c[p + k] * f + c[q + k] * (1 - f));
      out[i + 3] = sodium;
    }
    this.mains.needsUpdate = true;
  }

  dispose(): void { this.mains.dispose(); this.circuits.dispose(); }
}
