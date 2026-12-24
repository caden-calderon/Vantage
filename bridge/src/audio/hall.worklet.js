/**
 * The room the music sounds in: eight long delays that feed each other, each losing treble as it goes round, so a note darkens
 * as it dies away. A convolution of the same length costs twelve times the processor time.
 */
const LINES = [0.0713, 0.0869, 0.1031, 0.1187, 0.1361, 0.1549, 0.1753, 0.1987];
const SMEAR = [0.0067, 0.0113, 0.0191, 0.0307];
/** Seconds to fall by 60 dB in the bass; where the treble starts to go, in Hz. */
const FALL = 8.5, DARK = 2300, BEFORE = 0.032;

class Hall extends AudioWorkletProcessor {
  constructor() {
    super();
    const ring = (seconds) => new Float32Array(2 ** Math.ceil(Math.log2(seconds * sampleRate + 64)));
    this.lines = LINES.map((s, i) => ({ d: ring(s), n: s * sampleRate, keep: 10 ** ((-3 * s) / FALL), low: 0, base: 0, at: s * sampleRate, phase: i * 0.785, rate: (2 * Math.PI * (0.11 + 0.043 * i)) / sampleRate }));
    this.smear = [0, 1].map((c) => SMEAR.map((s) => ({ d: ring(s * 1.1), n: Math.round(s * (c ? 1.07 : 1) * sampleRate) })));
    this.early = [ring(BEFORE), ring(BEFORE)];
    this.wait = Math.round(BEFORE * sampleRate);
    this.k = 1 - Math.exp((-2 * Math.PI * DARK) / sampleRate);
    this.t = 0;
    this.out = new Float32Array(8);
    this.alive = true;
    this.port.onmessage = () => { this.alive = false; };
  }

  process([input], [[left, right]]) {
    const { lines, smear, early, out, k } = this, a = input[0], b = input[1] ?? input[0];
    let t = this.t, driveL = 0, driveR = 0;
    for (let i = 0; i < left.length; i++, t++) {
      for (let c = 0; c < 2; c++) {
        const e = early[c], m = e.length - 1;
        e[t & m] = a ? (c ? b[i] : a[i]) : 0;
        // Allpasses blur the attack into a cloud before it goes round.
        let x = e[(t - this.wait) & m];
        for (const s of smear[c]) { const q = s.d.length - 1, y = s.d[(t - s.n) & q], v = x + 0.62 * y; s.d[t & q] = v; x = y - 0.62 * v; }
        if (c) driveR = x; else driveL = x;
      }
      let sum = 0;
      for (let j = 0; j < 8; j++) {
        const l = lines[j], m = l.d.length - 1;
        // The walls breathe a little, or long notes would ring like metal.
        if ((t & 31) === 0) { l.phase += l.rate * 32; l.at = l.n + 40 * Math.sin(l.phase); }
        const whole = Math.floor(l.at), part = l.at - whole, y = l.d[(t - whole) & m] * (1 - part) + l.d[(t - whole - 1) & m] * part;
        l.low += (y - l.low) * k;
        l.base += (l.low - l.base) * 0.006;
        out[j] = (l.low * 0.93 + y * 0.07 - l.base * 0.35) * l.keep;
        sum += out[j];
      }
      sum *= 0.25;
      for (let j = 0; j < 8; j++) { const { d } = lines[j]; d[t & (d.length - 1)] = (j & 1 ? driveR : driveL) + out[j] - sum + 1e-20; }
      left[i] = 0.12 * driveL + 0.35 * (out[0] - out[2] + out[4] - out[6] + 0.4 * out[1]);
      right[i] = 0.12 * driveR + 0.35 * (out[1] - out[3] + out[5] - out[7] + 0.4 * out[0]);
    }
    this.t = t;
    return this.alive;
  }
}
registerProcessor('hall', Hall);
