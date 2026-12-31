"""The record a man plays to himself at night on the radio: the tune of the party (tune.py), half as fast, by somebody alone at an upright, and later a vibraphone. Its A over the middle is a little flat, which is what one listener calls about.

Same instruments as band.py (all CC0). usage: uv run --with numpy --with scipy tools/audio/night.py OUT_DIR    writes slow_1.wav and slow_2.wav
"""
import sys
from pathlib import Path

import band as players
import numpy as np
import tune

SR = players.SR
BPM = 63
FLAT = {69: (-34, -21), 57: (-14, -5)}
"""Hundredths of a half tone, for two strings of a note: the A one hears, and the one below it, which has gone along with it a little."""
PIANO = r"Player_vl1_rr1_([A-G]s?\d)\.wav"
UPRIGHT = r"([a-g]s?\d)_vl2_rr1\.wav"
MALLET = r"Vibes_soft_([A-G]s?\d)_v2_rr1_Main\.wav"
GRIPS = {"C": (52, 55, 59), "C6": (52, 57, 62), "C7": (52, 58, 62), "Am": (52, 55, 60), "Dm7": (53, 57, 60), "G7": (53, 59, 64), "F": (52, 57, 60), "Fm6": (53, 56, 62), "A7": (55, 61, 64), "F#o": (54, 60, 63), "D7": (54, 60, 64)}
ROOT = {"C": 36, "C6": 36, "C7": 36, "Am": 45, "Dm7": 38, "G7": 43, "F": 41, "Fm6": 41, "A7": 45, "F#o": 42, "D7": 38}


def play(first: int, bars: int, lead: str, seed: int) -> np.ndarray:
    """So many bars from the `first` of the tune on, and a last chord. Nobody counts for him: he waits before what he likes."""
    rng = np.random.default_rng(seed)
    beats = bars * 4
    # Each bar takes its own time, and the end of every fourth one hangs back.
    long = [60 / BPM * (1 + 0.05 * rng.normal() - 0.07 * np.sin(np.pi * (b % 16) / 16) + (0.22 if b % 16 >= 14 else 0) + (0.25 if b >= beats - 3 else 0)) for b in range(beats + 8)]
    edge = np.concatenate([[0.3], 0.3 + np.cumsum(long)])
    out = np.zeros(int((edge[beats] + 7) * SR))

    def at(beat: float) -> float:
        whole = int(beat)
        part = beat - whole
        return float(edge[whole] + (part / 0.5 * 0.58 if part <= 0.5 else 0.58 + (part - 0.5) / 0.5 * 0.42) * (edge[whole + 1] - edge[whole]))

    def put(kind: str, pattern: str, note: int, t: float, long_: float, loud: float, fall: float = 0.35) -> None:
        x, rate = players.nearest(kind, pattern, note, 0)
        for cents, much in ((FLAT[note][0], 0.8), (FLAT[note][1], 0.6)) if kind == "piano" and note in FLAT else ((0, 1.0),):
            y = players.shaped(players.played(x, rate * 2 ** (cents / 1200), int((long_ + fall) * SR)), 0.001, fall) / players.level(x, 0.01, 0.4)
            i = int(max(0, t + 0.008 * rng.normal()) * SR)
            y = y[: len(out) - i]
            out[i : i + len(y)] += y * much * 10 ** ((loud + 1.9 * rng.normal()) / 20)

    for many, a, b, how in tune.line(tune.A1 + "  " + tune.A2):
        a, b = float(a) - first * 4, float(b) - first * 4
        if not 0 <= a < beats:
            continue
        t, much = at(a) + (0.03 if a % 4 == 0 else 0), 3 * np.sin(np.pi * (a % 16) / 16) - 1.5 + (1.5 if "^" in how else 0) - (2 if b - a < 0.6 else 0)
        # What is written short is held here: his foot is down.
        for note in many:
            if lead == "vibes":
                put("vibes", MALLET, note, t, at(min(b, beats)) - t + 0.8, -1 + much, 0.9)
            else:
                put("piano", PIANO, note, t, at(min(b, beats)) - t + 0.45, much)
                if b - a >= 1.5:
                    put("piano", PIANO, tune.under(note, a), t + 0.02, at(min(b, beats)) - t + 0.3, -7)
    for half in range(bars * 2):
        name, b = tune.CHORDS[(first * 2 + half) % 32], half * 2
        put("piano" if lead == "piano" else "upright", PIANO if lead == "piano" else UPRIGHT, ROOT[name], at(b), at(b + 2) - at(b), -5 if lead == "piano" else -4)
        # The rest of the chord after it, one finger behind the other.
        for k, note in enumerate(GRIPS[name]):
            put("piano", PIANO, note, at(b + 1) + 0.035 * k + 0.02 * rng.random(), at(b + 2) - at(b + 1) + 0.25, -11 - (2 if lead == "vibes" else 0) + (k == 2))
    for k, note in enumerate((36, 52, 59, 62, 67, 76)):
        put("piano", PIANO, note, edge[beats] + 0.09 * k, 4.5, -7 - k * 0.5, 2)
    room = players.room(1.2, 2600, [(0.013, 0.3), (0.022, -0.2)], seed)
    from scipy.signal import fftconvolve
    out = out + 0.22 * fftconvolve(out, room)[: len(out)]
    n = int(3 * SR)
    out[-n:] *= np.cos(np.linspace(0, np.pi / 2, n)) ** 2
    return out / np.percentile(np.abs(out), 99.9) * 0.5


def records() -> list[np.ndarray]:
    return [play(0, 8, "piano", 5), play(8, 8, "vibes", 7)]


if __name__ == "__main__":
    for i, x in enumerate(records()):
        players.wav(x, Path(sys.argv[1]) / f"slow_{i + 1}.wav")
        print(f"slow_{i + 1}: {len(x) / SR:.1f} s")
