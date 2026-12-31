"""The one who calls from up there: a real voice (Freesound 876604, CC0) made into that of a much larger and older man.

It is played slower, as a tape is, so nothing is smeared: his breath lasts longer, his pitch falls, and the throat grows with it. All the way down that throat would be a giant's and his "ho" a "hoo", so a filter that
moves with the voice gives a part of it back. Then what the recording has little of: the breath an "h" is made of, and a chest that rings under it.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt

SR = 48000
N, HOP = 2048, 256
WINDOW = np.hanning(N + 1)[:N]


def _frames(x: np.ndarray) -> np.ndarray:
    pad = np.concatenate([np.zeros(N), x, np.zeros(2 * N)])
    return np.lib.stride_tricks.sliding_window_view(pad, N)[::HOP] * WINDOW


def _whole(frames: np.ndarray, length: int) -> np.ndarray:
    out, weight = np.zeros(len(frames) * HOP + N), np.zeros(len(frames) * HOP + N)
    for i, f in enumerate(frames):
        out[i * HOP : i * HOP + N] += f * WINDOW
        weight[i * HOP : i * HOP + N] += WINDOW**2
    return (out / np.maximum(weight, 1e-3))[N : N + length]


def throat(x: np.ndarray, pitch: float) -> np.ndarray:
    """What the throat makes of a voice never higher than that (Hz), in nepers, by frame and frequency: a line over the tops of its harmonics and not down into the gaps between them."""
    apart = pitch * N / SR
    tops = maximum_filter1d(np.log(np.abs(np.fft.rfft(_frames(x))) + 1e-5), max(3, round(1.1 * apart)), axis=1)
    return gaussian_filter1d(gaussian_filter1d(tops, 0.33 * apart, axis=1), 1.5, axis=0)


def _moved(line: np.ndarray, by: float) -> np.ndarray:
    """The same throat, its resonances at `by` times their pitch."""
    k = np.arange(line.shape[1])
    return np.stack([np.interp(k / by, k, row) for row in line])


def larger(x: np.ndarray, rate: float, size: float, pitch: float = 320) -> np.ndarray:
    """Played at `rate` of its speed; the resonances of the throat end up at `size` of where they were, whatever the rate."""
    slow = resample_poly(x, 1000, round(1000 * rate))
    if abs(size - rate) < 0.005:
        return slow
    line = throat(slow, pitch * rate)
    gain = np.clip(_moved(line, size / rate) - line, -4.5, 4.5)
    # Under the voice there is nothing to move, and over it only hiss.
    f = np.fft.rfftfreq(N, 1 / SR)
    gain *= np.interp(f, [0, 60, 110, 5000, 8000], [0, 0, 1, 1, 0])
    return _whole(np.fft.irfft(np.fft.rfft(_frames(slow)) * np.exp(gain), N), len(slow))


def _loud(x: np.ndarray, ms: float) -> np.ndarray:
    return np.sqrt(np.maximum(uniform_filter1d(x**2, int(ms * SR / 1000), mode="constant"), 0))


def onsets(x: np.ndarray) -> list[int]:
    """Where each "ho" begins to sound: louder than a sixth of the loudest, after it was nearly still."""
    e, out, still = _loud(x, 12), [], True
    top = e.max()
    for i in range(0, len(x), 48):
        if still and e[i] > 0.16 * top:
            out.append(i)
            still = False
        elif e[i] < 0.03 * top:
            still = True
    return out


def breathed(x: np.ndarray, much: float, seed: int) -> np.ndarray:
    """An "h" before every "o": air through the same throat, before the voice sets in, `much` against that voice. Without it, nobody a hundred metres down would hear more than "oh"."""
    rng, y = np.random.default_rng(seed), x.copy()
    line, f = throat(x, 170), np.fft.rfftfreq(N, 1 / SR)
    for at in onsets(x):
        rise, over = int(0.11 * SR), int(0.05 * SR)
        n = rise + over
        noise = rng.normal(size=n)
        # The air has no pitch and so not a voice's weight below; its first resonance is lost through the open glottis.
        shape = np.exp(line[min(len(line) - 1, (at + int(0.045 * SR) + N // 2) // HOP)]) * (np.maximum(f, 80) / 900) ** 0.75 * np.interp(f, [0, 350, 700, 2600, 6000], [0, 0.25, 1, 1, 0])
        air = fftconvolve(noise, np.fft.fftshift(np.fft.irfft(shape / shape.max(), N)) * np.hanning(N), "same")
        t = np.arange(n)
        air *= np.minimum(1, t / rise) ** 1.7 * np.clip((n - t) / over, 0, 1)
        voice = x[at : at + int(0.16 * SR)]
        air *= much * np.sqrt(np.mean(voice**2)) / np.sqrt(np.mean(air[int(0.5 * rise) : rise] ** 2))
        a = max(0, at - rise + int(0.012 * SR))
        cut = air[: len(y) - a]
        y[a : a + len(cut)] += cut
    return y


def chested(x: np.ndarray, much: float) -> np.ndarray:
    """What a barrel of a chest adds under a voice: two broad resonances that ring on for a moment."""
    t = np.arange(int(0.25 * SR)) / SR
    ring = sum(a * np.exp(-t / d) * np.sin(2 * np.pi * f * t) for f, d, a in ((118, 0.017, 1.0), (215, 0.011, 0.55)))
    low = fftconvolve(x, ring / np.sqrt(np.sum(ring**2)))[: len(x)]
    low = sosfiltfilt(butter(2, [65, 420], "band", fs=SR, output="sos"), low)
    return x + much * low * np.sqrt(np.mean(x**2) / np.mean(low**2))


def carrying(x: np.ndarray, much: float) -> np.ndarray:
    """Called and not said: whoever wants to be heard so far off presses more of his voice up over 700 Hz. Decibels."""
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (np.interp(np.log2(np.maximum(f, 1)), np.log2([500, 1000, 3200, 5000]), [0, much, much, 0]) / 20), len(x))


def laugh(x: np.ndarray, rate: float, size: float, chest: float, breath: float, press: float, seed: int) -> np.ndarray:
    """One call out of a recording at 48 kHz, one channel."""
    return breathed(carrying(chested(larger(x, rate, size), chest), press), breath, seed)
