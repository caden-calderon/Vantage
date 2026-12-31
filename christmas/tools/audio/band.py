"""The band that has just gone next door, and the record that plays the same tune: four or five people who do something else for a living, from the recordings of single notes that others have given away (all CC0, see CREDITS.md).

Two electric guitars through one small amplifier, a bass guitar, a drum kit and whoever has a harmonica in the garage; a vibraphone, an upright piano, a double bass and a drummer with brushes on the record. Both are played off one
clock, so that one can take over from the other in the middle of a bar.

usage: uv run tools/audio/band.py OUT_DIR [PART ...]    writes each part by itself as OUT_DIR/PART.npy (all of them without any), then band.wav and record.wav
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
import re
import subprocess
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np
import tune
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "out/audio/raw/band"
SR = 48000
SWING = 0.64
"""Where the second of two eighths falls in its beat."""
LONG = round(tune.BEATS * 60 / tune.BPM * SR)
"""Samples until it begins again."""


def when(beat: float) -> float:
    """Seconds: swung, and no steadier than people are; but whoever plays, plays by the same foot."""
    b = float(beat)
    whole, part = np.floor(b), b - np.floor(b)
    # Even eighths are bent to where the off-beat lies; threes are left alone.
    if abs(part * 3 - round(part * 3)) > 0.01:
        part = part / 0.5 * SWING if part <= 0.5 else SWING + (part - 0.5) / 0.5 * (1 - SWING)
    b = whole + part
    t = 2 * np.pi * b / tune.BEATS
    return b * 60 / tune.BPM + 0.022 * np.sin(3 * t + 1) + 0.013 * np.sin(12 * t) + 0.006 * np.sin(29 * t + 2)


def swell(beat: float) -> float:
    """How loud everybody is, together: they begin easily, make room for whoever plays alone, and by the last time round they have forgotten the neighbours."""
    marks = ((0, -1.2), (64, -0.6), (124, 0.4), (128, -2.6), (160, -1.6), (191, 0.2), (224, -1.2), (250, 0.6), (256, 1.2), (320, 1.6), (380, 2.0), (384, -1.2))
    return db(float(np.interp(float(beat) % tune.BEATS, [m[0] for m in marks], [m[1] for m in marks])))


class Hand:
    """Somebody's sense of time: he wanders a little ahead or behind for a bar or two, and besides no two strokes fall alike. Seconds."""

    def __init__(self, seed: int, lag: float, drift: float, slop: float) -> None:
        self.rng, self.lag, self.slop = np.random.default_rng(seed), lag, slop
        steps = self.rng.normal(size=tune.BEATS // 3)
        slow = np.fft.irfft(np.fft.rfft(steps) * np.exp(-((np.arange(tune.BEATS // 6 + 1) / 22) ** 2)), tune.BEATS // 3)
        self.slow = slow / slow.std() * drift

    def __call__(self, beat: float) -> float:
        b = float(beat)
        return when(b) + self.lag + float(np.interp(b / 3, np.arange(len(self.slow)), self.slow, period=len(self.slow))) + self.slop * float(self.rng.normal())


# --- Recorded notes
OCTAVE = {"bass": -12, "upright": 0, "guitar": -12, "harmonica": 12, "vibes": 12, "piano": 12, "small": 12, "glock": 12}
"""What each set calls a note, against what it sounds."""


@cache
def load(name: str) -> np.ndarray:
    """One recording, from just before it begins to sound."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", RAW / name, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(np.float64)
    a = int(np.argmax(np.abs(x) > 0.03 * np.abs(x).max()))
    return x[max(0, a - 96) :]


@cache
def notes(kind: str, pattern: str) -> dict[int, list[str]]:
    """What there is of an instrument: by the note it really sounds, the files."""
    out: dict[int, list[str]] = {}
    for f in sorted((RAW / kind).iterdir()):
        m = re.fullmatch(pattern, f.name)
        if m:
            n = m.group(1)
            n = n[0].upper() + n[1:].replace("s", "#")
            out.setdefault(tune.midi(n) + OCTAVE[kind], []).append(f"{kind}/{f.name}")
    assert out, f"nothing like {pattern} in {kind}"
    return out


def nearest(kind: str, pattern: str, note: int, turn: int) -> tuple[np.ndarray, float]:
    """The recording closest to a note, one of several in turn, and how much faster it has to be played."""
    have = notes(kind, pattern)
    near = min(have, key=lambda k: (abs(k - note), k))
    files = have[near]
    return load(files[turn % len(files)]), 2 ** ((note - near) / 12)


def level(x: np.ndarray, a: float = 0.0, b: float = 0.3) -> float:
    return float(np.sqrt(np.mean(x[int(a * SR) : int(b * SR)] ** 2)) + 1e-9)


def played(x: np.ndarray, rate: np.ndarray | float, n: int, skip: float = 0) -> np.ndarray:
    """n samples of a recording at another speed, or at one that changes."""
    at = skip * SR + (np.cumsum(np.broadcast_to(rate, n)) if np.ndim(rate) else np.arange(n) * rate)
    return np.interp(at, np.arange(len(x)), x, right=0.0)


def put(out: np.ndarray, x: np.ndarray, t: float) -> None:
    """Whatever sounds past the end sounds at the beginning."""
    i = round(t * SR) % LONG
    while len(x):
        n = min(len(x), LONG - i)
        out[i : i + n] += x[:n]
        x, i = x[n:], 0


def shaped(x: np.ndarray, rise: float, fall: float) -> np.ndarray:
    a, b = min(len(x), max(1, int(rise * SR))), min(len(x), max(1, int(fall * SR)))
    x = x.copy()
    x[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return x


def db(v: float) -> float:
    return 10 ** (v / 20)


def band(x: np.ndarray, freq: float | list[float], kind: str, order: int = 2) -> np.ndarray:
    """A filter that goes round with the tune, or nearly: it has heard the end before it begins."""
    sos = butter(order, freq, kind, fs=SR, output="sos")
    w = min(len(x), SR)
    return sosfilt(sos, np.concatenate([x[-w:], x]))[w:]


def bell(x: np.ndarray, hz: float, gain: float, wide: float = 1.0) -> np.ndarray:
    """So many decibels more or less round a pitch."""
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (gain / 20 * np.exp(-((np.log2(np.maximum(f, 1) / hz) / wide) ** 2))), len(x))


# --- Who plays what
Line = list[tuple[list[int], float, float, str]]


def spread(parts: list[tuple[int, str]]) -> Line:
    """Lines and the bar each begins with."""
    return [n for bar, text in parts for n in tune.line(text, bar * 4)]


A1, A2, B = tune.A1, tune.A2, tune.B
TUNE = spread([(0, A1), (8, tune.A2B), (24, A2), (56, tune.A2B), (64, tune.A1C), (72, A2), (88, tune.A2C)])
"""Where the first guitar has the tune: low, on the wound strings, an octave under where one would whistle it."""
ALONE = spread([(16, B), (32, tune.SOLO_1), (40, tune.SOLO_2), (48, B), (80, B)])
ANSWERS = spread([(19, tune.ANSWER), (51, tune.ANSWER), (83, tune.ANSWER)])
MIDDLE = spread([(48, B), (80, B)])


PEALS = [n for bar, text in ((8, tune.A2B), (24, A2), (56, tune.A2B), (64, tune.A1C), (72, A2), (88, tune.A2C)) for n in tune.line(text, bar * 4) if float(n[1]) % 8 < 3.2 and float(n[1]) - bar * 4 < 20]
"""The peals alone, from the second time on: there is a toy glockenspiel in the house, and somebody has found it."""


def harp(lead: Line, seed: int = 3) -> np.ndarray:
    """A mouth harmonica held against the microphone: it has the middle part, and later on it goes along with the tune. Reeds speak late and there is always air beside the note; hands open and close round it."""
    hand, out = Hand(seed, 0.016, 0.008, 0.006), np.zeros(LONG)
    rng = hand.rng
    todo = sorted(lead, key=lambda n: n[1])
    for i, ([note], a, b, how) in enumerate(todo):
        t0, t1 = hand(a), when(b)
        after = todo[i + 1] if i + 1 < len(todo) else None
        tied = after is not None and abs(float(after[1]) - float(b)) < 0.01
        t1 = t0 + 0.6 * (t1 - t0) if "." in how else t1 + 0.012 if tied else t1 - 0.05
        long = t1 - t0
        x, rate = nearest("harmonica", r"Hohner-Special20_Vib_([A-G]\d)\.wav" if long > 0.6 else r"Hohner-Special20_Normal_([A-G]\d)\.wav", note, i)
        n = int((long + 0.05) * SR)
        t = np.arange(n) / SR
        bent = -55 * np.exp(-((t / 0.07) ** 1.6)) if "/" in how else -25 * np.exp(-t / 0.02)
        y = played(x, rate * 2 ** (bent / 1200), n, 0.03) / level(x, 0.1, 0.6)
        # Hands open: from dull to clear; and on a long one the diaphragm shakes it.
        open_ = np.clip(t / 0.22, 0, 1) if long > 0.3 else np.full(n, 0.6)
        y = band(y, 1500, "low", 1) * (1 - open_) + y * open_
        wah = (0.62 + 0.38 * open_) * (1 + 0.16 * np.clip((t - 0.45) / 0.3, 0, 1) * np.sin(2 * np.pi * 5.6 * t))
        y += band(rng.normal(size=n), [900, 4500], "band", 1) * (0.05 + 0.1 * np.exp(-t / 0.03))
        push = db(2.2 * ("^" in how) - 2.2 * (long < 0.28 and float(a) % 1 == 0) + 1.2 * rng.normal())
        put(out, shaped(y * wah * push, 0.014, 0.045) * swell(a), t0)
    out *= 0.12
    # A cheap microphone into the other channel of the same amplifier.
    out = np.tanh(3.0 * band(band(out, 200, "high"), 2600, "low") + 0.15) - np.tanh(0.15)
    return out + 0.5 * around(out, room(1.1, 2600, [(0.021, 0.3), (0.037, -0.25)], 77))


def twang(lead: Line, down: int, hand: Hand, bite: float) -> np.ndarray:
    """One guitar, one string at a time or two, dry. `bite`: how near the bridge he picks. A note is slid into from below, held with a shaking arm, and let go before the next: strings are stopped by fingers and fingers are lifted."""
    rng, out = hand.rng, np.zeros(LONG)
    todo = sorted(lead, key=lambda n: n[1])
    for i, (many, a, b, how) in enumerate(todo):
        after = todo[i + 1] if i + 1 < len(todo) else None
        for k, note in enumerate(many):
            t0, t1 = hand(a) + 0.007 * k, when(b)
            if "." in how:
                t1 = t0 + 0.5 * (t1 - t0)
            elif after is None or abs(float(after[1]) - float(b)) > 0.01:
                t1 += 0.12
            long, hard = t1 - t0, "^" in how or len(many) > 1
            x, rate = nearest("guitar", r"twang_([a-g]b?\d)_f_rr\d\.wav" if hard else r"twang_([a-g]b?\d)_mf_rr\d\.wav", note + down, i)
            n = int((long + 0.04) * SR)
            t = np.arange(n) / SR
            cents = 5 * rng.normal()
            if "~" in how:
                cents -= 60 * np.clip(1 - t / 0.06, 0, 1)
            elif "/" in how:
                cents -= 30 * np.clip(1 - t / 0.03, 0, 1)
            if long > 0.5:
                cents = cents + 6 * np.clip((t - 0.25) / 0.3, 0, 1) * np.sin(2 * np.pi * 5.3 * t)
            y = played(x, rate * 2 ** (cents / 1200), n) / level(x, 0.02, 0.3)
            pick = band(y[: int(0.3 * SR)], 1800, "high", 1) * np.exp(-np.arange(min(n, int(0.3 * SR))) / SR / 0.03) * bite
            y[: len(pick)] += pick
            off = abs(float(a) % 1 - 0.5) < 0.01
            if rng.random() < 0.55:
                # The finger comes off, or squeaks on along the winding.
                noise, _ = nearest("guitar", r"release_([a-g]b?\d)_rr\d\.wav", note + down, i)
                put(out, shaped(noise[: int(0.16 * SR)], 0.001, 0.05) / (np.abs(noise).max() + 1e-9) * (0.25 + 0.35 * rng.random()) * swell(a), t0 + long - 0.01)
            put(out, shaped(y * db(2.6 * hard + 0.8 * off - 1.8 * (long < 0.3 and not off) + 1.9 * rng.normal() - 2.5 * (len(many) > 1)) * swell(a), 0.0008, 0.03), t0)
    return out * 0.12


def chank(hand: Hand) -> np.ndarray:
    """The second guitar: short chords on the second and the fourth beat, a brush of muted strings on the others, and a push into the next bar when he feels like it."""
    rng, out = hand.rng, np.zeros(LONG)
    grips = {"C": (55, 60, 64, 69), "C6": (55, 60, 64, 69), "C7": (55, 58, 64, 67), "Am": (52, 57, 60, 64), "Dm7": (53, 57, 60, 65), "G7": (53, 55, 59, 65), "F": (53, 57, 60, 65), "Fm6": (53, 56, 60, 62), "A7": (52, 55, 61, 64), "F#o": (54, 57, 60, 63), "D7": (54, 57, 60, 62)}
    for bar in range(tune.BARS):
        strokes = [(1, 1.0, 0.2), (3, 1.0, 0.2)]
        if rng.random() < 0.3:
            strokes.append((3.5, 0.8, 0.3))
        if rng.random() < 0.25:
            strokes.append((2.5, 0.55, 0.12))
        if stops(bar * 4 + 1):
            strokes = [(0, 1.15, 0.3)]
        elif stops(bar * 4 + 3):
            strokes = [(0, 1.1, 0.3)]
        elif tune.pushed(bar * 4 + 3.5):
            strokes = [(1, 1.0, 0.2), (2.5, 0.6, 0.14), (3.5, 1.5, 0.45)]
        for beat, much, long in strokes:
            b = bar * 4 + beat
            up, t0 = beat % 1 != 0, hand(b)
            for k, note in enumerate(grips[tune.chord((b + 0.5) % tune.BEATS)]):
                x, rate = nearest("guitar", r"staccato_([a-g]b?\d)_rr\d\.wav" if long < 0.25 else r"twang_([a-g]b?\d)_f_rr\d\.wav", note, 3 * bar + k + int(beat))
                n = int((long + 0.03) * SR)
                y = played(x, rate, n) / level(x, 0.02, 0.3) * np.exp(-np.arange(n) / SR / 0.16)
                put(out, shaped(y, 0.0008, 0.035) * much * 0.4 * db(1.8 * rng.normal() + (1.5 if k == 3 else 0)) * swell(b), t0 + (0.013 + 0.004 * rng.random()) * (3 - k if up else k))
    return out * 0.12


def amplifier(x: np.ndarray, drive: float, wet: float, shiver: float) -> np.ndarray:
    """A small one with a twelve inch loudspeaker, turned up to where it begins to complain; its springs; and the slow shiver somebody has left on."""
    x = bell(band(x, 85, "high"), 420, -4, 0.8)
    x = np.tanh(drive * x + 0.2) - np.tanh(0.2)
    # Paper cone: a hump at the bottom, a bark at two and a half, and nothing over five.
    x = band(band(bell(bell(x, 2400, 3, 0.6), 150, 2, 0.6), 4000, "low"), 80, "high")
    # Two coils of wire: every echo comes back smeared, its treble later than its bass.
    n = int(2.4 * SR)
    f = np.fft.rfftfreq(n, 1 / SR)
    ir = np.zeros(n)
    for late, turn, loss in ((0.0331, 1, 1.45), (0.0427, -1, 1.7)):
        # All echoes at once: a ring in which the sound goes round.
        delay = np.exp(-2j * np.pi * f * late * (1 + 0.55 * (np.minimum(f, 4000) / 4000) ** 2.5))
        ir += np.fft.irfft(delay / (1 - turn * db(-loss) * delay) * np.exp(-((f / 3400) ** 4)) * (f > 150), n)
    ir *= np.clip((n - np.arange(n)) / (0.3 * SR), 0, 1)
    spring = around(x, ir / np.sqrt(np.sum(ir**2)))
    slow = 1 - shiver * (0.5 + 0.5 * np.sin(2 * np.pi * np.arange(LONG) / LONG * round(5.4 * LONG / SR)))
    return (x + wet * spring) * slow


def around(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """What a room makes of it, the end of it over the beginning."""
    y = fftconvolve(x, ir)
    out = y[:LONG].copy()
    out[: len(y) - LONG] += y[LONG:]
    return out


def walk(seed: int = 1) -> list[tuple[float, int, float]]:
    """Four to the bar from one root to the next, the way everybody does it: root, on through the chord, and into the next one from a half tone beside it. Now and then a skip before the beat."""
    rng, out = np.random.default_rng(seed), []

    def root(beat: int, near: int) -> int:
        pc = tune.TONES[tune.chord(beat % tune.BEATS)][0]
        return min((pc + 12 * o for o in range(2, 6) if 28 <= pc + 12 * o <= 48), key=lambda n: abs(n - near) + 0.02 * abs(n - 36))

    now = 36
    beat = 0
    while beat < tune.BEATS:
        span = 4 if tune.chord(beat) == tune.chord(beat + 2) and beat % 4 == 0 else 2
        r = root(beat, now)
        easy = beat % 128 < 32 and beat < 160 and beat % 4 == 0
        ahead = root(beat + span, r + (3 if r < 36 else -3))
        tones = tune.TONES[tune.chord(beat)]
        third, fifth = r + (tones[1] - tones[0]) % 12, r + (tones[2] - tones[0]) % 12
        into = ahead + (-1 if ahead > r or rng.random() < 0.45 else 1)
        if easy:
            # Two to the bar, for the first eight: there has to be something left to do.
            out += [(beat, r, db(1.0)), (beat + 2, r + (tones[2] - tones[0]) % 12 - (12 if r > 34 else 0) if span == 4 else root(beat + 2, r), db(0.2))]
            now, beat = root((beat + 4) % tune.BEATS, r), beat + 4
            continue
        if span == 2:
            way = [r, into if abs(into - r) > 0 else fifth]
        elif rng.random() < 0.5:
            way = [r, third, fifth, into]
        else:
            low = fifth - 12 if fifth - 12 >= 28 and ahead < r else fifth
            way = [r, r if rng.random() < 0.3 else third, low, into]
        for k, n in enumerate(way):
            out.append((beat + k, int(n), db((1.0 if k % 2 == 0 else -0.5) + 0.7 * rng.normal())))
            if k % 2 == 1 and rng.random() < 0.13:
                out.append((beat + k + 0.5, int(n), db(-5)))
        now = ahead
        beat += span
    # Where all of them push, he is there with the next bar's root, and stays on it.
    pushes = [b / 2 for b in range(tune.BEATS * 2) if tune.pushed(b / 2)]
    out = [n for n in out if not any(p < n[0] <= p + 0.5 for p in pushes)] + [(p, root(int(p + 0.5) % tune.BEATS, 36), db(2.0)) for p in pushes]
    return sorted(out)


def low_end(kind: str, pattern: str, rest: Callable[[float], bool], seed: int = 1) -> np.ndarray:
    hand, out = Hand(seed + 40, -0.002, 0.007, 0.005), np.zeros(LONG)
    line = [n for n in walk(seed) if not rest(n[0])]
    for i, (beat, note, much) in enumerate(line):
        t0 = hand(beat)
        t1 = when(line[i + 1][0]) if i + 1 < len(line) else when(beat + 1)
        x, rate = nearest(kind, pattern, note, i)
        n = int((min(t1 - t0, 0.62) * 0.9 + 0.03) * SR)
        put(out, shaped(played(x, rate, n) * (0.55 + 0.6 * np.exp(-np.arange(n) / SR / 0.13)) / level(x, 0.02, 0.25) * much * swell(beat), 0.002, 0.045), t0)
    # Its loudspeaker is as large as a tea tray.
    return bell(out, 75, 4.5, 0.9) * 0.13


def stops(beat: float) -> bool:
    """Whether only the saxophone and the drums go on here: the end of every middle part, and four bars of the second time round, where everybody else hits once and holds his breath."""
    bar = beat / 4
    if bar % 32 >= 23 and bar % 32 < 24:
        return beat % 4 >= 1
    return 56 <= bar < 60 and not (beat % 4 < 1)


def brushes(hard: bool = False) -> np.ndarray:
    """The same tune with wire on the skin: one brush goes round and round, the other taps, and a ride cymbal so soft that one hears the stick more than the brass. `hard`: in the garage, with everybody dancing."""
    hand, out = Hand(27 if hard else 17, 0.004, 0.007 if hard else 0.006, 0.007 if hard else 0.005), np.zeros(LONG)
    up = 3 if hard else 0
    rng = hand.rng

    def hit(name: str, beat: float, gain: float, long: float = 4.0, late: float = 0) -> None:
        put(out, shaped(load(f"swirly/{name}.wav")[: int(long * SR)], 0.002, 0.08) * gain * db(1.5 * rng.normal()) * swell(beat), hand(beat) + late)

    for bar in range(tune.BARS):
        b0, c = bar * 4, bar // 32
        ride = (bar // 8) % 4 == 2 or c > 0
        for beat in (0, 2):
            # Half a turn of the wrist to two beats; it is the brush that swings.
            hit(f"stir_dl{1 + (bar + beat) % 4}_rr{1 + int(rng.integers(4))}", b0 + beat, 0.2 if hard else 0.28, 0.98, -0.02)
        if not stops(b0 + 1):
            for beat in (1, 3):
                hit(f"snare_hit_vl{int(rng.integers(6, 9)) + up}_rr{1 + int(rng.integers(4))}_top", b0 + beat, 0.5 if hard else 0.55, 0.5, 0.008)
                hit(f"hh_foot_vl{int(rng.integers(3, 6)) + up}_rr{1 + int(rng.integers(4))}", b0 + beat, 0.35, 0.3)
            for beat, much in ((0, 0.8), (1, 1), (1.5, 0.55), (2, 0.8), (3, 1), (3.5, 0.6)) if ride else ((1.5, 0.35), (3.5, 0.4)):
                hit(f"ride_vl{int(rng.integers(4, 8) + 2 * (c == 2))}_rr{1 + int(rng.integers(4))}" if ride else f"snare_hit_vl{int(rng.integers(3, 6))}_rr{1 + int(rng.integers(4))}_top", b0 + beat, (0.42 if hard else 0.34) * much, 2.2, 0.007 * rng.normal())
        hit(f"marching_kick_vl{int(rng.integers(3, 6)) + up}_rr{1 + int(rng.integers(4))}_reso", b0, 0.9 if hard else 0.6, 0.5)
        if rng.random() < 0.7:
            hit(f"marching_kick_vl{int(rng.integers(2, 5)) + up}_rr{1 + int(rng.integers(4))}_reso", b0 + 2, 0.8 if hard else 0.5, 0.5)
        if hard and tune.pushed(b0 + 3.5):
            hit(f"marching_kick_vl9_rr{1 + bar % 4}_reso", b0 + 3.5, 1.0, 0.5)
            hit(f"snare_hit_vl10_rr{1 + bar % 4}_top", b0 + 3.5, 0.5, 0.5)
            hit(f"crash_vl4_rr{1 + bar % 4}", b0 + 3.5, 0.16, 2.0)
        if hard and bar % 8 == 7:
            # Round the drums, a little too soon.
            for k, what in enumerate(("snare_hit", "snare_hit", "tom_mlow", "tom_mlow", "tom_floor", "tom_floor")[(bar // 8) % 3 :]):
                name = f"{what}_vl{6 + k}_rr{1 + k % 4}" + ("_top" if what == "snare_hit" else "")
                hit(name, b0 + 4 - (6 - (bar // 8) % 3 - k) / 3, 0.75, 0.9, -0.005 * k)
        elif bar % 8 == 7:
            for k in range(3):
                hit(f"snare_hit_vl{7 + k}_rr{1 + k}_top", b0 + 3 + k / 3, 0.7, 0.5)
        if bar % 32 == 0:
            hit(f"crash_vl2_rr{1 + c}", b0, 0.3, 5.0)
    return out


def jingles(soft: bool) -> np.ndarray:
    """Sleigh bells: a strap of them on the second and the fourth, the whole of the last time round on every eighth. Somebody without an instrument has been given them."""
    hand, out = Hand(21, -0.002, 0.012, 0.007), np.zeros(LONG)
    rng = hand.rng
    hits = [load(f"small/{n}") for n in ("sleighbell2_hit_2.wav", "Sleighbells_Hit_rr1_Mid.wav", "Sleighbells_Hit_rr2_Mid.wav")]
    for half in range(tune.BEATS * 2):
        beat, c = half / 2, half // 256
        if stops(beat) or (c == 0 and beat % 32 < 16 and beat < 32):
            continue
        two = beat % 2 == 1
        much = (0.9 if two else 0.45 if beat % 1 == 0 else 0.3) * (1 if c == 2 else 0.8 if two else 0)
        if much and not (c == 1 and beat < 192):
            x = hits[half % 3]
            put(out, shaped(x[: int(0.5 * SR)] / level(x, 0, 0.15), 0.001, 0.2) * much * db(1.2 * rng.normal()), hand(beat))
    return out * (0.02 if soft else 0.028)


def floor() -> np.ndarray:
    """Oak boards on joists under some twenty pairs of shoes: nothing of the shoes, only that the floor gives, more or less with the beat."""
    hand, out = Hand(41, 0.01, 0.012, 0.022), np.zeros(LONG)
    rng, src = hand.rng, load("../798870.ogg")
    e = uniform_filter1d(src**2, 480)[::240]
    at = [i * 240 for i in range(8, len(e) - 200) if e[i] == e[max(0, i - 40) : i + 40].max() and e[i] > 0.05 * e.max()]
    for beat in range(tune.BEATS):
        for b, much in ((beat, 1.0 if beat % 2 else 0.75), (beat + 0.5, 0.45)):
            for _ in range(int(rng.integers(1, 4))):
                i = at[int(rng.integers(len(at)))] - 960
                put(out, shaped(played(src[i : i + SR // 2], 0.42 + 0.14 * rng.random(), SR // 3), 0.004, 0.15) * much * (0.4 + 0.6 * rng.random()) * swell(b), hand(b) + 0.03 * rng.random())
    out = band(out, [45, 210], "band")
    # Nobody lands harder than the joists let him.
    return np.tanh(out / np.percentile(np.abs(out), 97)) * 0.3


def struck(kind: str, pattern: Callable[[bool], str], lead: Line, seed: int, ring: float, second: Callable[[int, float], int] | None = None, octave: int = 0) -> np.ndarray:
    """Hammers or mallets: a note rings `ring` seconds beyond its time."""
    hand, out = Hand(seed, 0.012, 0.009, 0.005), np.zeros(LONG)
    rng = hand.rng
    for i, (many, a, b, how) in enumerate(lead):
        all_ = [n + octave for n in many] + ([second(many[-1], float(a)) + octave] if second and float(b - a) >= 1 else [])
        for k, note in enumerate(all_):
            hard = "^" in how
            x, rate = nearest(kind, pattern(hard), note, i)
            t0 = hand(a) + 0.006 * k
            n = int((when(b) - when(a) + ring) * SR)
            put(out, shaped(played(x, rate, n) / level(x, 0.01, 0.4) * db(2.5 * hard + 1.6 * rng.normal() - 3 * (k > 0) - 2 * (float(b - a) < 0.6 and float(a) % 1 == 0)) * swell(a), 0.0008, min(0.25, ring)), t0)
    return out * 0.1


def comping(seed: int = 12) -> np.ndarray:
    """The left hand and a little of the right: chords off the beat, two or three to the bar, never quite where one waits for them."""
    hand, out = Hand(seed, 0.006, 0.01, 0.006), np.zeros(LONG)
    rng = hand.rng
    # Under the tune, and never beside a note of it.
    grips = {"C": (52, 55, 57, 62), "C6": (52, 55, 57, 62), "C7": (52, 55, 58, 62), "Am": (52, 55, 57, 60), "Dm7": (53, 57, 60, 62), "G7": (53, 55, 59, 62), "F": (53, 57, 60, 62), "Fm6": (53, 56, 60, 62), "A7": (52, 55, 61), "F#o": (54, 57, 60, 63), "D7": (54, 57, 60, 62)}
    shapes = (((1.5, 0.4), (3, 0.3)), ((0, 0.35), (1.5, 0.9)), ((0.5, 0.35), (2.5, 0.8)), ((1.5, 0.35), (2.5, 0.35), (3.5, 0.4)))
    for bar in range(tune.BARS):
        for beat, long in shapes[int(rng.integers(4))] if not stops(bar * 4 + 1) else ((0, 0.3),):
            b = bar * 4 + beat
            t0 = hand(b)
            for k, note in enumerate(grips[tune.chord(b + 0.5)]):
                x, rate = nearest("piano", r"Player_vl1_rr1_([A-G]s?\d)\.wav", note, 0)
                put(out, shaped(played(x, rate, int((long + 0.12) * SR)) / level(x, 0.01, 0.4) * db(rng.normal() - (2 if k == 0 else 0)), 0.001, 0.1) * swell(b), t0 + 0.004 * k)
    return out * 0.05


def room(seconds: float, bright: float, first: list[tuple[float, float]], seed: int) -> np.ndarray:
    """The answer of a room: a few near walls, then what is left of all of them."""
    n = int(seconds * 1.6 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    tail = rng.normal(size=n) * np.exp(-6.9 * t / seconds) * np.clip((t - 0.006) / 0.02, 0, 1)
    f = np.fft.rfftfreq(n, 1 / SR)
    tail = np.fft.irfft(np.fft.rfft(tail) / (1 + (f / bright) ** 2) * (f > 60), n)
    tail /= np.sqrt(np.sum(tail**2))
    for at, loud in first:
        tail[int(at * SR)] += loud
    return tail


VIBES = [(0, A1), (8, tune.A2B), (24, A2), (56, tune.A2B), (64, tune.A1C), (72, A2), (88, tune.A2C)]
PARTS: dict[str, Callable[[], np.ndarray]] = {
    "first": lambda: amplifier(0.8 * twang(TUNE, 0, Hand(5, 0.012, 0.009, 0.008), 0.6) + 0.75 * twang(TUNE, -12, Hand(5, 0.02, 0.009, 0.008), 0.5) + twang(ALONE + ANSWERS, 0, Hand(6, 0.017, 0.012, 0.009), 0.5), 0.9, 0.24, 0.07),
    "second": lambda: amplifier(chank(Hand(8, -0.003, 0.008, 0.005)), 0.8, 0.16, 0.0),
    "harp": lambda: harp(MIDDLE + spread([(72, A2), (88, A2)])),
    "peal": lambda: struck("glock", lambda hard: r".*_([A-G]s?\d)_.*\.wav", PEALS, 23, 0.9, None, 12),
    "bass": lambda: low_end("bass", r"([a-g]b?\d)_vl2_rr\d\.wav", stops),
    "drums": lambda: brushes(True),
    "bells": lambda: jingles(False),
    # The record.
    "vibes": lambda: struck("vibes", lambda hard: rf"Vibes_{'hard' if hard else 'soft'}_([A-G]s?\d)_v2_rr1_Main\.wav", spread(VIBES + [(48, B), (19, tune.ANSWER), (51, tune.ANSWER), (83, tune.ANSWER)]), 31, 0.5, tune.under),
    "piano": lambda: struck("piano", lambda hard: rf"Player_vl{2 if hard else 1}_rr1_([A-G]s?\d)\.wav", spread([(16, B), (32, tune.SOLO_1), (40, tune.SOLO_2), (80, B)]), 32, 0.12, None) + comping(),
    "upright": lambda: low_end("upright", r"([a-g]b?\d)_vl3_rr\d\.wav", stops, 1),
    "brushes": brushes,
    "strap": lambda: jingles(True),
    "floor": floor,
}


def tails() -> list[tuple[str, np.ndarray]]:
    """What is still in the air of the garage when they have just gone: a ride cymbal that swings on its stand, and one string of a guitar left leaning at its amplifier (a C)."""
    t = np.arange(8 * SR) / SR
    ride = sum(much * np.pad(load(f"drums/{ear}_ride_ride_vl3_rr2.flac")[: len(t)], (0, max(0, len(t) - len(load(f"drums/{ear}_ride_ride_vl3_rr2.flac")[: len(t)])))) for ear, much in (("room", 1.0), ("oh", 0.8)))
    crash = np.pad(load("drums/room_crash_crash_vl1_rr2.flac")[: len(t)], (0, max(0, len(t) - len(load("drums/room_crash_crash_vl1_rr2.flac")[: len(t)]))))
    # Nobody hears the stick: it was struck before one came. And it swings, once in nine tenths of a second, less and less.
    sway = 1 + 0.35 * np.exp(-t / 4) * np.sin(2 * np.pi * 1.1 * t)
    brass = shaped((ride + 0.5 * crash) * sway, 0.02, 2.5)
    x, rate = nearest("guitar", r"twang_([a-g]b?\d)_f_rr\d\.wav", 48, 0)
    out = np.zeros(LONG)
    out[: 6 * SR] = played(x, rate, 6 * SR) / level(x, 0.02, 0.3) * 0.12
    string = shaped(amplifier(out, 1.6, 0.5, 0.2)[int(0.12 * SR) : 6 * SR], 0.03, 2.5)
    return [("cymbal", brass / np.abs(brass).max() * 0.35), ("string", string / np.abs(string).max() * 0.3)]


def loudness(x: np.ndarray) -> float:
    """Level where it plays, dB, by the ear's own idea of it, roughly."""
    y = band(x, 180, "high", 1)
    e = np.sqrt(np.maximum(uniform_filter1d(y**2, SR // 5, mode="wrap")[:: SR // 20], 0))
    return 20 * np.log10(np.sqrt(np.mean(e[e > 0.25 * np.percentile(e, 90)] ** 2)) + 1e-9)


def mixed(parts: dict[str, np.ndarray], levels: dict[str, float]) -> np.ndarray:
    return sum(x * db(levels[n] - loudness(x)) for n, x in parts.items())


GARAGE = {"vibes": -16, "first": -21, "second": -27, "piano": -20, "upright": -14.5, "brushes": -18.5, "drums": -28}
"""The same players as on the record, louder and on worse things: the guitar goes along with the vibraphone, note for note, both through one amplifier."""
RECORD = {"vibes": -14.5, "piano": -18, "upright": -16.5, "brushes": -21, "strap": -28, "floor": -27}


def garage(parts: dict[str, np.ndarray]) -> np.ndarray:
    """All of them on one carpet before a big wooden door, between studs and plywood: nobody has mixed anything, and everything gets into everything."""
    wired = ("vibes", "first", "second")
    amp = mixed({n: parts[n] for n in wired}, GARAGE)
    # A twelve inch loudspeaker in an open box, turned up a little further than it likes.
    amp = band(band(np.tanh(2.6 * amp) / 2.6, 110, "high", 1), 3900, "low")
    x = amp + mixed({n: v for n, v in parts.items() if n not in wired}, GARAGE)
    x = x + 0.26 * around(band(x, 160, "high", 1), room(0.75, 3800, [(0.0071, 0.5), (0.0113, -0.4), (0.0172, 0.35), (0.0241, 0.3), (0.031, -0.2)], 51))
    return np.tanh(0.55 * x) / 0.55


def pressed(parts: dict[str, np.ndarray]) -> np.ndarray:
    """A long playing record of 1961 that has been to nineteen parties."""
    x = mixed({n: p for n, p in parts.items() if n != "floor"}, {n: v for n, v in RECORD.items() if n != "floor"})
    x = x + 0.3 * around(band(x, 250, "high", 1), room(1.3, 3000, [(0.012, 0.3), (0.019, -0.25), (0.031, 0.2)], 52))
    # Its hole is not quite in the middle: a whole number of turns, or the seam would lurch.
    t, turns = np.arange(LONG) / SR, round(LONG / SR / 1.8)
    x = np.interp((t + 0.0009 * np.sin(2 * np.pi * turns * t * SR / LONG)) * SR, np.arange(LONG), x, period=LONG)
    x = np.tanh(0.8 * bell(band(band(x, 48, "high"), 8200, "low"), 1900, 4, 1.1)) / 0.8
    rng = np.random.default_rng(61)
    dust = np.zeros(LONG)
    for _ in range(420):
        at, n = int(rng.integers(LONG - 400)), int(rng.integers(8, 60))
        dust[at : at + n] += rng.choice([-1, 1]) * rng.exponential(0.006) * np.exp(-np.arange(n) / (n / 4))
    # And round it the room it is played in: whoever danced to it is only heard as long as nobody looks.
    x = x + parts["floor"] * db(RECORD["floor"] - loudness(parts["floor"]) + 4)
    return x + band(band(dust, 6500, "low", 1), 400, "high", 1) + 0.0011 * band(rng.normal(size=LONG), [90, 5200], "band", 1)


def make(names: list[str], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        np.save(folder / f"{n}.npy", PARTS[n]().astype(np.float32))


def mix(folder: Path) -> dict[str, np.ndarray]:
    got = {n: np.load(folder / f"{n}.npy").astype(np.float64) for n in PARTS}
    return {"band": garage({n: got[n] for n in GARAGE}), "record": pressed({n: got[n] for n in RECORD})}


def wav(x: np.ndarray, path: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", path], input=x.astype(np.float32).tobytes(), check=True)


if __name__ == "__main__":
    out, *asked = sys.argv[1:]
    folder = Path(out)
    make([a for a in asked if a in PARTS] or ([] if asked else list(PARTS)), folder)
    if not asked or "mix" in asked:
        for name, x in mix(folder).items():
            wav(x * 0.5 / np.percentile(np.abs(x), 99.9), folder / f"{name}.wav")
            print(name, f"{len(x) / SR:.1f} s, crest {20 * np.log10(np.abs(x).max() / np.sqrt(np.mean(x**2))):.1f} dB")
