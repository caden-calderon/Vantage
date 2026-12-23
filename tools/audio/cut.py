# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Fetches the recordings named in public/audio/CREDITS.md and cuts them into the sounds the page plays.

usage: uv run tools/audio/cut.py [SOURCE_DIR [ROW ...]]    (default out/audio/raw, and every row; needs ffmpeg and curl)
Writes public/audio/*.ogg, each a row of short sounds, and src/audio/cuts.json, which says where each one lies.
"""
import json
import subprocess
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, fftconvolve, sosfiltfilt

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/audio/raw"
OUT = ROOT / "public/audio"
SR = 48000
GAP = 0.08

FREESOUND = {
    "559459": 2679905, "613849": 9250976, "419708": 2247456, "773740": 13973196, "500556": 10752666,
    "181252": 499617, "719961": 2247456, "512741": 2587400, "717845": 97550, "717890": 97550, "448391": 2294740, "850705": 9616576,
    "437243": 213249, "2689": 2211, "840628": 16682330, "567945": 97550, "585151": 97550, "717909": 97550,
}
VCSL = "https://raw.githubusercontent.com/sgossner/VCSL/master/Chordophones/Zithers/"
# The key is the pitch each string was really tuned to, as a MIDI note.
TRANH = {46.99: "B1", 49.2: "C#2", 51.27: "D#2", 54.11: "F#2", 56.2: "G#2", 59.12: "B2", 61.53: "C#3", 63.09: "D#3", 65.93: "F#3", 67.93: "G#3", 71: "B3", 75.02: "D#4", 77.94: "F#4"}
PIANO = {33: "A0", 39: "D#1", 45: "A1", 51: "D#2", 57: "A2", 63: "D#3", 69: "A3"}
BOWED = {70: "A#3_Main_LongBow_rr2", 74: "D4_Main_LongBow_rr1", 80: "G#4_Main_LongBow_rr1"}


def source(name: str) -> Path:
    """A recording by Freesound number or by path in VCSL, fetched once."""
    if name in FREESOUND:
        path, url = RAW / f"{name}.ogg", f"https://cdn.freesound.org/previews/{name[:3]}/{name}_{FREESOUND[name]}-hq.ogg"
    else:
        path, url = RAW / name.replace("/", "_").replace(" ", "").replace("#", "s"), VCSL + urllib.parse.quote(name)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sfL", "-A", "Mozilla/5.0", "-o", path, url], check=True)
    return path


def load(name: str, start: float = 0, length: float = 1000, channels: int = 1) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(length), "-i", source(name), "-ac", str(channels), "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, channels).astype(np.float64)


def passband(x: np.ndarray, freq: float | list[float], kind: str, order: int = 2) -> np.ndarray:
    return sosfiltfilt(butter(order, freq, kind, fs=SR, output="sos"), x, axis=0)


def level(x: np.ndarray, ms: float) -> np.ndarray:
    """Loudness in dB, one value a millisecond."""
    n = int(ms * SR / 1000)
    return 20 * np.log10(np.sqrt(np.maximum(uniform_filter1d(np.mean(x**2, axis=1), n, mode="constant")[:: SR // 1000], 0)) + 1e-7)


def fade(x: np.ndarray, rise: float, fall: float) -> np.ndarray:
    x = x.copy()
    a, b = int(rise * SR), int(fall * SR)
    x[:a] *= np.sin(np.linspace(0, np.pi / 2, a))[:, None] ** 2
    x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b))[:, None] ** 2
    return x


def presence(x: np.ndarray, ms: float = 120) -> float:
    """How loud the loudest moment is where the ear is keen."""
    return float(level(passband(x, [350, 9000], "band"), ms)[10:-10].max())


def footsteps(name: str, start: float, length: float, count: int, span: tuple[float, float], drop: float = 27) -> list[np.ndarray]:
    """The cleanest single steps of a walk: quiet on both sides, one swell of crunching, no stray clicks."""
    x = passband(load(name, start, length), 55, "high")
    y = passband(x, 150, "high", 4)
    e, fine = level(y, 20), level(y, 3)
    floor, top = np.percentile(e, 8), np.percentile(e, 97)
    on = e > max(top - drop, floor + 6)
    found: list[tuple[float, int, int]] = []
    i = 0
    while i < len(on):
        if on[i]:
            j = last = i
            while j < len(on) and j - last < 130:
                last = j if on[j] else last
                j += 1
            seconds = (last - i) / 1000
            if span[0] <= seconds <= span[1] and i > 80 and last < len(on) - 160 and e[i:last].max() > top - 10:
                body = fine[i:last]
                # A click stands far over what surrounds it.
                around = np.array([np.median(body[max(0, k - 50) : k + 50]) for k in range(len(body))])
                clicks = float(np.max(body - around)) + 0.5 * float(np.max(fine[last : last + 120]) - top + 25)
                found.append((clicks, i, last))
            i = last
        i += 1
    chosen = sorted(found)[:count]
    print(f"{name}: {len(found)} clean steps, took {len(chosen)}, clicks {chosen[0][0]:.0f} to {chosen[-1][0]:.0f} dB")
    out = []
    for _, a, b in sorted(chosen, key=lambda c: c[1]):
        # The landing: where it first comes within 16 dB of its loudest.
        a += max(0, int(np.argmax(e[a:b] > e[a:b].max() - 16)) - 25)
        cut = fade(x[a * 48 : (b + 60) * 48], 0.006, 0.09)
        out.append(cut * 10 ** ((-26 - presence(cut)) / 20))
    return out


def pieces(name: str, spans: list[tuple[float, float]], high: float, rise: float, fall: float, target: float) -> list[np.ndarray]:
    x = passband(load(name), high, "high")
    out = []
    for a, b in spans:
        cut = fade(x[int(a * SR) : int(b * SR)], rise, fall)
        out.append(cut * 10 ** ((target - presence(cut)) / 20))
    return out


def rolls(spans: list[tuple[str, float, float]]) -> list[np.ndarray]:
    """Whole claps of far thunder with their long tails, cleared of birds and wind above and of what no speaker moves below."""
    out = []
    for name, a, b in spans:
        x = passband(passband(load(name, a, b - a), 22, "high"), 1300, "low")
        x = fade(x, 1.2, 5)
        out.append(x * 0.6 / np.abs(x).max())
    return out


def claps(spans: list[tuple[str, float, float]], channels: int, tail: float) -> list[np.ndarray]:
    """Close thunder from the instant it breaks: `start` lies a little before that. The bang keeps its edge, and what the room or the rain adds later is dulled away."""
    out = []
    for name, start, length in spans:
        x = passband(load(name, start, length + 1, channels), 24, "high")
        e = np.sqrt(uniform_filter1d(np.mean(x**2, axis=1), SR // 200))
        a = max(0, int(np.argmax(e > e.max() * 0.12)) - SR // 250)
        x = x[a : a + int(length * SR)]
        # The recorder's own hiss, once the treble of the thunder is gone.
        t = np.arange(len(x))[:, None] / SR
        dull = passband(x, 1800, "low", 1)
        x = fade(x + (dull - x) * np.clip((t - 1.5) / 3, 0, 1), 0.002, tail)
        out.append(x * 0.8 / np.abs(x).max())
    return out


def loop(name: str, start: float, length: float, high: float, target: float) -> np.ndarray:
    """A stretch whose end runs into its beginning. GAP seconds of either side are kept so the seam is clear of the codec."""
    over = 3.0
    x = passband(load(name, start, length + over, 2), high, "high")
    n, m = int(length * SR), int(over * SR)
    ramp = np.linspace(0, np.pi / 2, m)[:, None]
    body = x[:n].copy()
    body[:m] = x[:m] * np.sin(ramp) + x[n : n + m] * np.cos(ramp)
    # Slow swells are levelled out: the page makes its own gusts.
    e = fftconvolve(np.tile(np.mean(passband(body, 200, "high") ** 2, axis=1), 3), np.hanning(2 * SR) / SR, "same")[n : 2 * n]
    body *= (np.sqrt(np.mean(e)) / np.sqrt(e))[:, None] ** 0.8
    body *= 10 ** (target / 20) / np.sqrt(np.mean(passband(body, 200, "high") ** 2))
    g = int(GAP * SR)
    return np.concatenate([body[-g:], body, body[:g]])


def note(path: str, length: float, high: float, target: float) -> np.ndarray:
    x = load(path)
    a = max(0, int(np.argmax(np.abs(x) > 0.08 * np.abs(x).max())) - 240)
    x = passband(x, high, "high")[a : a + int(length * SR)]
    x = fade(x, 0.003, min(2.5, length / 3))
    return x * 10 ** ((target - 10 * np.log10(np.mean(x[: SR // 2] ** 2))) / 20)


def write(name: str, cuts: list[np.ndarray], rate: int, extra: list[dict] | None = None) -> list[dict]:
    g = np.zeros((int(GAP * SR), cuts[0].shape[1]))
    row, table, at = [g], [], len(g)
    peak = max(np.abs(c).max() for c in cuts)
    assert peak < 0.9, f"{name} peaks at {peak:.2f}: lower its target"
    for i, c in enumerate(cuts):
        table.append({"at": round(at / SR, 5), "for": round(len(c) / SR, 5), **(extra[i] if extra else {})})
        row += [c, g]
        at += len(c) + len(g)
    x = np.concatenate(row).astype(np.float32)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", str(x.shape[1]), "-i", "-", "-map_metadata", "-1", "-c:a", "libopus", "-b:a", f"{rate}k", OUT / f"{name}.ogg"], input=x.tobytes(), check=True)
    print(f"{name}: {len(cuts)} sounds, {len(x) / SR:.0f} s, {(OUT / f'{name}.ogg').stat().st_size / 1024:.0f} KB, peak {20 * np.log10(peak):.0f} dB")
    return table


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = [*FREESOUND, *(f"Dan Tranh/Normal/{n}_f_1.wav" for n in TRANH.values()),
             *(f"Upright Piano, Knight/Sustains/Player_vl1_rr1_{n}.wav" for n in PIANO.values()),
             *(f"Psaltery, Bowed and Plucked/LongBow/BowedPsaltery_{n}.wav" for n in BOWED.values())]
    rows = sys.argv[2:]
    if not rows:
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(source, names))

    def midi(d: dict) -> list[dict]:
        return [{"midi": m} for m in d]

    jobs = {
        "deep": lambda: write("deep", footsteps("419708", 0, 150, 18, (0.34, 0.75)), 96),
        "packed": lambda: write("packed", footsteps("559459", 0, 45, 14, (0.3, 0.6)) + footsteps("613849", 0, 12, 8, (0.2, 0.52)), 96),
        "quick": lambda: write("quick", footsteps("559459", 43, 49, 14, (0.16, 0.42)) + footsteps("773740", 14, 25, 6, (0.18, 0.4)), 96),
        "scuff": lambda: write("scuff", pieces("500556", [(10.75, 11.5), (11.5, 12.2), (11.95, 12.7)], 120, 0.12, 0.35, -26), 96),
        "cloth": lambda: write("cloth", pieces("448391", [(21.7, 22.9), (23.85, 24.95), (25.4, 26.1), (28.0, 28.45), (28.5, 29.1), (30.1, 30.85)], 180, 0.08, 0.2, -26)
                               + pieces("850705", [(1.2, 1.9), (2.3, 2.9), (3.4, 4.0), (4.0, 4.7), (6.4, 7.0), (8.4, 9.1)], 180, 0.12, 0.25, -26), 80),
        "breath": lambda: write("breath", pieces("512741", [(0.12, 1.14), (2.5, 3.52), (4.84, 5.86), (7.1, 8.26), (9.42, 10.54)], 170, 0.12, 0.3, -26)
                                + pieces("512741", [(1.2, 2.56), (3.56, 4.9), (5.92, 7.18), (8.32, 9.5), (10.64, 11.6)], 170, 0.03, 0.5, -26), 80,
                                [{"in": i < 5} for i in range(10)]),
        "thunder": lambda: write("thunder", rolls([("717845", 43.2, 64), ("717845", 75.5, 93), ("717845", 147, 167), ("717890", 1.6, 21), ("717890", 129, 147), ("717890", 149.5, 171)]), 40),
        # Within a few hundred metres: the tearing crack and the bang. In stereo, as it was all round whoever stood there.
        "crack": lambda: write("crack", claps([("437243", 20.7, 9), ("2689", 0.45, 9), ("840628", 0.5, 8)], 2, 4), 128),
        # From half a kilometre or so: blunter, in several blows.
        "clap": lambda: write("clap", claps([("567945", 1.6, 13), ("585151", 3.2, 15), ("717909", 3.6, 13)], 1, 5), 64),
        "hush": lambda: write("hush", [loop("719961", 60, 31, 120, -33)], 160),
        "breeze": lambda: write("breeze", [loop("181252", 34, 27, 70, -31)], 144),
        "zither": lambda: write("zither", [note(f"Dan Tranh/Normal/{n}_f_1.wav", 6.4, 60, -24) for n in TRANH.values()], 96, midi(TRANH)),
        "piano": lambda: write("piano", [note(f"Upright Piano, Knight/Sustains/Player_vl1_rr1_{n}.wav", 11, 28, -20) for n in PIANO.values()], 80, midi(PIANO)),
        "bowed": lambda: write("bowed", [note(f"Psaltery, Bowed and Plucked/LongBow/BowedPsaltery_{n}.wav", 6.4, 120, -28) for n in BOWED.values()], 80, midi(BOWED)),
    }
    table = json.loads((ROOT / "src/audio/cuts.json").read_text()) if rows else {}
    jobs = {k: v for k, v in jobs.items() if not rows or k in rows}
    with ThreadPoolExecutor(5) as pool:
        table |= dict(zip(jobs, pool.map(lambda j: j(), jobs.values()), strict=True))
    text = ",\n".join(f'  "{k}": [\n' + ",\n".join(f"    {json.dumps(c)}" for c in v) + "\n  ]" for k, v in table.items())
    (ROOT / "src/audio/cuts.json").write_text("{\n" + text + "\n}\n")


main()
