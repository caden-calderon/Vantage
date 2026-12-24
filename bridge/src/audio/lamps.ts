import { Dial, clamp, db, smooth } from './shelf';
import type { Lean } from './lean';
import type { Listener } from './soundscape';

export interface Lamps { bay: number; x: number; height: number }

/** Mains at 50 Hz: iron and drivers sing at twice that and its multiples. The first few carry the hum, the tail is the trace of buzz. */
const PARTIALS = [0, 0.8, 0.6, 0.16, 0.42, 0.1, 0.24, 0.06, 0.17, 0.04, 0.09, 0.03, 0.07, 0.012, 0.018, 0.01, 0.022, 0.006, 0.009, 0.005, 0.011, 0.004, 0.005, 0.003, 0.007, 0.002, 0.003, 0.002, 0.005];

const fract = (v: number) => v - Math.floor(v);
/** The same bay always sounds the same. */
const quirk = (bay: number, side: number, n: number) => fract(Math.sin(bay * 12.9898 + side * 78.233 + n * 37.719) * 43758.5453);

interface Voice { side: number; odd: number; bay: number; hum: OscillatorNode; body: BiquadFilterNode; detune: Dial; own: number; ring: Dial; peak: Dial; dull: Dial; gain: Dial; pan: Dial }

/** A lamp hums in every bay of both railings. Only the two nearest on each side are played; the rest are lost in them. */
export class Hum {
  private voices: Voice[] = [];

  constructor(ctx: BaseAudioContext, out: AudioNode, private lamps: Lamps) {
    const wave = ctx.createPeriodicWave(new Float32Array(PARTIALS.length), new Float32Array(PARTIALS.map((p, i) => (i % 3 ? p : -p))));
    for (const side of [-1, 1]) for (const odd of [0, 1]) {
      const hum = ctx.createOscillator(), body = ctx.createBiquadFilter(), dull = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
      hum.setPeriodicWave(wave); hum.frequency.value = 100;
      body.type = 'peaking'; body.Q.value = 3; dull.type = 'lowpass'; dull.Q.value = 0.4; gain.gain.value = 0;
      hum.connect(body).connect(dull).connect(gain).connect(pan).connect(out);
      hum.start();
      this.voices.push({ side, odd, bay: NaN, hum, body, own: 0, detune: new Dial(hum.detune, 0.1, true), ring: new Dial(body.frequency, 0.1, true), peak: new Dial(body.gain, 0.1, true), dull: new Dial(dull.frequency, 0.12, true), gain: new Dial(gain.gain), pan: new Dial(pan.pan, 0.08) });
    }
  }

  update(who: Listener, { hum, pitch, buzz }: Lean, now: number): void {
    const { bay, x, height } = this.lamps, rx = Math.cos(who.yaw), rz = -Math.sin(who.yaw);
    for (const v of this.voices) {
      // Nearest bay with this voice's parity. It changes over a whole bay away, where its share has faded to nothing.
      const at = Math.round((who.z / bay - v.odd) / 2) * 2 + v.odd, off = who.z / bay - at;
      const q = (n: number) => quirk(at, v.side, n);
      if (at !== v.bay) {
        v.bay = at;
        v.own = (q(0) - 0.5) * 7;
        v.ring.set(200 * (1 + Math.floor(q(1) * 4)) * (0.97 + 0.06 * q(2)), now);
      }
      v.detune.set(v.own + 100 * pitch, now);
      v.peak.set((2 + 7 * q(3)) * (1 + 0.7 * buzz), now);
      const share = Math.cos((Math.PI / 2) * clamp(Math.abs(off))), dx = v.side * x - who.x, dz = -off * bay;
      const flat = Math.hypot(dx, dz), near = Math.abs(dx), dy = who.y - height;
      // Bending over the railing brings the ear down to the lamp and past the stone that hides it.
      const lean = smooth(1.5, 0.75, near) * smooth(-0.15, -0.8, who.pitch), d = Math.hypot(flat, dy * (1 - 0.45 * lean));
      const right = (dx * rx + dz * rz) / Math.max(flat, 0.3), ahead = (dx * rz - dz * rx) / Math.max(flat, 0.3);
      const open = smooth(3.4, 0.8, near) * (0.6 + 0.4 * share) + 0.6 * lean;
      v.gain.set(hum * share * (0.75 + 0.5 * q(4)) * db(-39.5 - 17 * Math.log10(d / 1.8) - 5 * (1 - clamp(open)) + 3 * lean + 1.2 * ahead), now);
      v.dull.set(420 + 2100 * open * (0.75 + 0.25 * ahead) * (0.7 + 0.6 * q(5)) * 2 ** (1.3 * buzz), now);
      v.pan.set(clamp(right * 0.85 * smooth(0.2, 1.5, flat), -0.85, 0.85), now);
    }
  }

  stop(): void { for (const v of this.voices) { v.hum.stop(); v.hum.disconnect(); } }
}
