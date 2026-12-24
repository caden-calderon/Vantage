import { clamp, db, release } from './shelf';
import type { Listener } from './soundscape';

/**
 * A great temple bell, hung low and struck once with a beam: its note against the strike, how loud, how many seconds it takes to
 * fall by 60 dB. The lowest lasts longest, and each is two voices a hair apart, because no bell is quite round: that is its slow wave.
 */
const VOICES = [[0.5, 0.5, 26, 0.21], [1, 1, 19, 0.34], [1.2, 0.4, 13, 0.5], [1.5, 0.22, 9, 0.6], [2.01, 0.42, 8, 0.8], [2.67, 0.16, 5, 1.1], [3.02, 0.12, 4, 1.3], [4.1, 0.07, 2.4, 1.7], [5.4, 0.04, 1.5, 2.1]];

/** Rings it from across the lake. The snow between takes the stroke itself and most of the upper voices. `key`: semitones, so that it agrees with the lamps and the music. */
export function toll(ctx: BaseAudioContext, out: AudioNode, who: Listener, bearing: number, key: number, random: () => number): void {
  const now = ctx.currentTime + 0.05, note = 116.54 * 2 ** (key / 12);
  const far = ctx.createBiquadFilter(), low = ctx.createBiquadFilter(), pan = ctx.createStereoPanner(), sum = ctx.createGain();
  far.type = low.type = 'lowpass'; far.frequency.value = 620; low.frequency.value = 900; far.Q.value = low.Q.value = 0.4;
  pan.pan.value = clamp(-0.55 * Math.sin(bearing - who.yaw), -0.55, 0.55);
  sum.gain.value = db(-21.5);
  // What comes back from the far shore, later and duller.
  const echo = ctx.createDelay(2), back = ctx.createGain(), dull = ctx.createBiquadFilter();
  echo.delayTime.value = 0.83; back.gain.value = 0.3; dull.type = 'lowpass'; dull.frequency.value = 340;
  sum.connect(far).connect(low).connect(pan).connect(out);
  sum.connect(echo).connect(dull).connect(back).connect(pan);
  const voices = VOICES.flatMap(([ratio, loud, seconds, wave]) => [-0.5, 0.5].map((side) => {
    const o = ctx.createOscillator(), g = ctx.createGain(), full = loud * (side < 0 ? 0.55 : 0.4) * (0.9 + 0.2 * random());
    o.frequency.value = note * ratio + side * wave;
    // Padded wood on bronze: the sound opens rather than strikes, the low voices last.
    g.gain.setValueAtTime(0, now);
    g.gain.linearRampToValueAtTime(full, now + 0.03 + 0.09 / ratio);
    g.gain.setTargetAtTime(0, now + 0.13, seconds / 6.9);
    o.connect(g).connect(sum);
    o.start(now); o.stop(now + seconds * 1.1);
    return [o, g, seconds] as const;
  }));
  for (const [o, g] of voices.slice(2)) release(o, g);
  // The longest voice ends last, and takes the rest of it all away.
  release(voices[0][0], voices[0][1]); release(voices[1][0], voices[1][1], sum, far, low, pan, echo, back, dull);
}
