"""What is on the line when somebody at last stands before the payphone that rings: a room with a clock in it, and at the far end of the house an upright. Whoever plays leaves off in the middle of a bar and comes to the telephone. Nobody has
said anything; so nobody is there. The tune is Gustav Holst's of 1906. Called from cut.py."""
from collections.abc import Callable

import band as players
import made
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve
from voices import band, ends, lines, pressed, wire

SR = made.SR
SAID = "nobody_3"
# Beats at 74 to the minute: note, when, how long. The second line of it, and the first bar of the third.
TUNE = [(67, 0, 1.5), (69, 1.5, 0.5), (67, 2, 1), (62, 3, 1), (67, 4, 3.4), (69, 8, 1.5), (70, 9.5, 0.5), (72, 10, 1), (69, 11, 1), (67, 12, 1.4)]
UNDER = [(53, 0, 2), (57, 0, 2), (50, 2, 2), (55, 2, 2), (48, 4, 3.6), (55, 4, 3.4), (53, 8, 2), (60, 8, 2), (57, 10, 2), (52, 12, 1.2)]
# Whole tones apart, and called an octave lower than they sound.
KEYS = {names: 12 * (octave + 2) + step for octave in (2, 3) for names, step in ((f"C#{octave}", 1), (f"D#{octave}", 3), (f"F{octave}", 5), (f"G{octave}", 7), (f"A{octave}", 9), (f"B{octave}", 11))}


def piano(load: Callable[..., np.ndarray], knight: str) -> np.ndarray:
    beat, out, rng = 60 / 74, np.zeros(int(13.5 * SR)), np.random.default_rng(3)
    kept: dict[str, np.ndarray] = {}
    for notes, loud in ((TUNE, 1.0), (UNDER, 0.5)):
        for note, at, long in notes:
            name = min(KEYS, key=lambda k: abs(KEYS[k] - note))
            if name not in kept:
                kept[name] = load(f"{knight}vl1_rr1_{name}.wav", 0, 6)[:, 0]
            x, up = kept[name], 2 ** ((note - KEYS[name]) / 12)
            x = np.interp(np.arange(int(len(x) / up)) * up, np.arange(len(x)), x)[: int((long * beat + 0.25) * SR)]
            x = ends(x / np.abs(x).max(), 0.001, 0.22) * loud * rng.uniform(0.8, 1.05)
            i = int((at * beat + 0.05 + rng.normal(0, 0.012) + (0.018 if loud < 1 else 0)) * SR)
            out[i : i + len(x)] += x[: len(out) - i]
    return out


def line(load: Callable[..., np.ndarray], knight: str, ticks: list[np.ndarray], steps: list[np.ndarray], hook: np.ndarray) -> np.ndarray:
    n, rng = int(24.5 * SR), np.random.default_rng(8)
    t, out = np.arange(n) / SR, np.zeros(n)

    def lay(x: np.ndarray, at: float, loud: float) -> None:
        i = int(at * SR)
        out[i : i + len(x)] += loud * x[: n - i]

    far, near = players.room(0.9, 1500, [(0.011, 0.4), (0.019, -0.35), (0.031, 0.3)], 21), players.room(0.42, 3400, [(0.0043, 0.5), (0.0079, -0.4), (0.0121, 0.33)], 22)
    # Two doors off: more of the house than of the strings.
    x = piano(load, knight)
    x = band(0.35 * x + 0.9 * fftconvolve(x, far)[: len(x)], 1500, "low", 1)
    lay(x / np.abs(x).max(), 0.5, 0.17)
    # The lid is not shut; a stool; five steps on boards, each nearer.
    for i, x in enumerate(steps[:5]):
        # Lighter than whoever these boots were.
        y = np.interp(np.arange(int(len(x) / 1.2)) * 1.2, np.arange(len(x)), x[:, 0]) / np.abs(x).max()
        y = band(0.5 * y + 0.8 * fftconvolve(y, near)[: len(y)], 700 + 420 * i, "low", 1)
        lay(y, 12.7 + 0.62 * i + rng.normal(0, 0.02), 0.055 * 1.3**i)
    told = lines(SAID)
    for x, at, loud, top, wet in ((told[0], 16.4, 0.5, 6000, 0.15), (told[1], 18.5, 0.5, 6000, 0.15), (told[2], 20.6, 0.33, 3600, 0.4)):
        # A tongue that lets go before the word is louder on a wire than the word.
        first = np.flatnonzero(uniform_filter1d(np.abs(x), int(0.05 * SR)) > 0.3 * np.percentile(np.abs(x), 98))[0]
        x = ends(x[max(0, first - int(0.03 * SR)) :], 0.025, 0.05)
        if wet > 0.3:
            # Turned away she drops her voice, and on a wire that was taken for a man's.
            x = np.interp(np.arange(int(len(x) / 1.09)) * 1.09, np.arange(len(x)), x)
        y = pressed(x, 0.35) / np.percentile(np.abs(x), 99.5)
        lay(band((1 - 0.4 * wet) * y + wet * fftconvolve(y, near)[: len(y)], top, "low", 1), at, loud)
    for i in range(24):
        y = ticks[i % len(ticks)][:, 0]
        lay(y / np.abs(y).max(), 0.25 + i, 0.03 * (0.75 if i % 2 else 1))
    x = wire(out)
    hush = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) / np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / SR), 200)), n)
    hush = band(wire(hush), 1100, "low", 1)
    x += 0.0024 * hush / np.sqrt(np.mean(hush**2)) * np.interp(t, np.linspace(0, t[-1], 13), rng.uniform(0.7, 1.2, 13))
    # Put down; and what is left is a dead wire.
    put = int((20.6 + len(told[2]) / SR + 0.55) * SR)
    x[put:] *= np.exp(-np.arange(n - put) / SR / 0.004)
    y = np.tanh(2 * wire(np.concatenate([hook[:, 0], np.zeros(4800)])) / np.abs(hook).max()) * 0.15
    x[put : put + len(y)] += y[: n - put]
    x = np.tanh(1.6 * x / 0.6) * 0.6 / 1.6
    return ends(x[: put + len(y)], 0.03, 0.1)
