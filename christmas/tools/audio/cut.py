# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Fetches the recordings named in public/audio/CREDITS.md, cuts them into the sounds the page plays, and makes the ones nobody recorded (tools/audio/made.py).

usage: uv run tools/audio/cut.py [SOURCE_DIR [ROW ...]]    (default out/audio/raw, and every row; needs ffmpeg and curl)
Writes public/audio/*.ogg, each a row of short sounds, and src/audio/cuts.json, which says where each one lies.
"""
import json
import subprocess
import sys
import urllib.parse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import made
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, fftconvolve, sosfiltfilt

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/audio/raw"
OUT = ROOT / "public/audio"
SR = made.SR
GAP = 0.08

FREESOUND = {
    "559459": 2679905, "613849": 9250976, "419708": 2247456, "773740": 13973196, "500556": 10752666,
    "181252": 499617, "719961": 2247456, "512741": 2587400, "448391": 2294740, "850705": 9616576,
    "172404": 2814100, "732880": 1544275, "387896": 2341984, "320479": 4834203, "434841": 1738686, "574427": 97550, "841541": 6998158,
    "637566": 612689, "339322": 1154439, "139970": 968325, "131599": 823769, "637546": 612689, "698992": 4452941,
}
# Items of archive.org, and the file in each.
SONGS = {
    "EDIS-SRP-0194-08": "EDIS-SRP-0194-08.mp3",
    "loc-jukebox-11978-silent-night-holy-night": "jukebox-11978_silent-night-holy-night.mp3",
    "loc-jukebox-10792-the-first-nowell": "jukebox-10792_the-first-nowell.mp3",
    "loc-jukebox-15242-it-came-upon-the-midnight-clear": "jukebox-15242_it-came-upon-the-midnight-clear.mp3",
}
VCSL = "https://raw.githubusercontent.com/sgossner/VCSL/master/Idiophones/Struck Idiophones/"
# The key is the pitch each bar really sounds, as a MIDI note: an octave over the name on the file.
SOFT = {60: "C3", 64: "E3", 67: "G3", 71: "B3", 74: "D4", 77: "F4", 81: "A4", 84: "C5", 88: "E5"}
BOWED = {64: "E3", 67: "G3", 74: "D4", 81: "A4"}
CHIME = {72.01: "C4", 81.01: "A4"}


def source(name: str) -> Path:
    """A recording by Freesound number, archive.org item or path in VCSL, fetched once."""
    if name in FREESOUND:
        path, url = RAW / f"{name}.ogg", f"https://cdn.freesound.org/previews/{int(name) // 1000}/{name}_{FREESOUND[name]}-hq.ogg"
    elif name in SONGS:
        path, url = RAW / f"{name}.mp3", f"https://archive.org/download/{name}/{SONGS[name]}"
    else:
        path, url = RAW / name.replace("/", "_").replace(" ", "").replace("#", "s"), urllib.parse.quote(VCSL + name, safe=":/")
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


def footsteps(name: str, start: float, length: float, count: int, span: tuple[float, float], drop: float = 27, high: float = 55, fall: float = 0.09) -> list[np.ndarray]:
    """The cleanest single steps of a walk: quiet on both sides, one swell of crunching, no stray clicks."""
    x = passband(load(name, start, length), high, "high")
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
        cut = fade(x[a * 48 : (b + 60) * 48], 0.006, fall)
        out.append(cut * 10 ** ((-26 - presence(cut)) / 20))
    return out


def pieces(name: str, spans: list[tuple[float, float]], high: float, rise: float, fall: float, target: float, low: float = 0) -> list[np.ndarray]:
    x = passband(load(name), high, "high")
    if low:
        x = passband(x, low, "low")
    out = []
    for a, b in spans:
        cut = fade(x[int(a * SR) : int(b * SR)], rise, fall)
        out.append(cut * 10 ** ((target - presence(cut)) / 20))
    return out


def seam(x: np.ndarray, target: float) -> np.ndarray:
    """Sets the level of what already runs round without a seam, and keeps GAP seconds of either side so the seam is clear of the codec."""
    x = x * 10 ** (target / 20) / np.sqrt(np.mean(passband(np.tile(x, (3, 1)), 200, "high")[len(x) : 2 * len(x)] ** 2))
    g = int(GAP * SR)
    return np.concatenate([x[-g:], x, x[:g]])


def loop(name: str, start: float, length: float, high: float, target: float, channels: int = 2) -> np.ndarray:
    """A stretch whose end runs into its beginning."""
    over = 3.0
    x = passband(load(name, start, length + over, channels), high, "high")
    n, m = int(length * SR), int(over * SR)
    assert len(x) >= n + m, f"{name} is too short"
    ramp = np.linspace(0, np.pi / 2, m)[:, None]
    body = x[:n].copy()
    body[:m] = x[:m] * np.sin(ramp) + x[n : n + m] * np.cos(ramp)
    # Slow swells are levelled out: the page makes its own gusts.
    e = fftconvolve(np.tile(np.mean(passband(body, 200, "high") ** 2, axis=1), 3), np.hanning(2 * SR) / SR, "same")[n : 2 * n]
    body *= (np.sqrt(np.mean(e)) / np.sqrt(e))[:, None] ** 0.8
    return seam(body, target)


def note(path: str, length: float, high: float, target: float, rise: float = 0.003, low: float = 0, within: tuple[float, float] = (0, 0.5)) -> np.ndarray:
    x = load(path)
    a = max(0, int(np.argmax(np.abs(x) > 0.08 * np.abs(x).max())) - 240)
    x = passband(x, high, "high")
    if low:
        x = passband(x, low, "low")
    x = fade(x[a : a + int(length * SR)], rise, min(2.5, length / 3))
    return x * 10 ** ((target - 10 * np.log10(np.mean(x[int(within[0] * SR) : int(within[1] * SR)] ** 2))) / 20)


def record(name: str, start: float, length: float) -> np.ndarray:
    """An old record as it is, crackle and all, evened out a little as a radio station would."""
    x = passband(load(name, start, length), [90, 6500], "band")
    e = fftconvolve(np.mean(x**2, axis=1), np.hanning(4 * SR) / (2 * SR), "same")
    x *= (np.sqrt(np.mean(e)) / np.sqrt(e + 0.03 * np.mean(e)))[:, None] ** 0.5
    x = fade(x, 0.8, 2.5)
    # The odd scratch would set the level for all the rest.
    x *= 10 ** (-23 / 20) / np.sqrt(np.mean(x**2))
    return np.tanh(x / 0.7) * 0.7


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
    rows = sys.argv[2:]

    def midi(d: dict) -> list[dict]:
        return [{"midi": m} for m in d]

    def talk() -> list[dict]:
        said = made.talk()
        return write("talk", [x for _, x in said], 20, [{"who": w} for w, _ in said])

    jobs: dict[str, Callable[[], list[dict]]] = {
        # The visitor.
        "deep": lambda: write("deep", footsteps("419708", 0, 150, 18, (0.34, 0.75)), 88),
        "packed": lambda: write("packed", footsteps("559459", 0, 45, 14, (0.3, 0.6)) + footsteps("613849", 0, 12, 8, (0.2, 0.52)), 96),
        "quick": lambda: write("quick", footsteps("559459", 43, 49, 14, (0.16, 0.42)) + footsteps("773740", 14, 25, 6, (0.18, 0.4)), 96),
        # A heel on something hard, and a sole that slips a little before it holds.
        "ice": lambda: write("ice", footsteps("172404", 0, 137, 11, (0.1, 0.25), 24, 130, 0.05), 88),
        "scrape": lambda: write("scrape", footsteps("732880", 0, 12.2, 7, (0.2, 1.0), 16, 320, 0.12), 80),
        "scuff": lambda: write("scuff", pieces("500556", [(10.75, 11.5), (11.5, 12.2), (11.95, 12.7)], 120, 0.12, 0.35, -26), 88),
        "cloth": lambda: write("cloth", pieces("448391", [(21.7, 22.9), (23.85, 24.95), (25.4, 26.1), (28.0, 28.45), (28.5, 29.1), (30.1, 30.85)], 180, 0.08, 0.2, -26)
                               + pieces("850705", [(1.2, 1.9), (2.3, 2.9), (3.4, 4.0), (4.0, 4.7), (6.4, 7.0), (8.4, 9.1)], 180, 0.12, 0.25, -26), 72),
        "breath": lambda: write("breath", pieces("512741", [(0.12, 1.14), (2.5, 3.52), (4.84, 5.86), (7.1, 8.26), (9.42, 10.54)], 170, 0.12, 0.3, -26)
                                + pieces("512741", [(1.2, 2.56), (3.56, 4.9), (5.92, 7.18), (8.32, 9.5), (10.64, 11.6)], 170, 0.03, 0.5, -26), 72,
                                [{"in": i < 5} for i in range(10)]),
        # The air.
        "hush": lambda: write("hush", [loop("719961", 60, 31, 120, -33)], 128),
        "flakes": lambda: write("flakes", [seam(made.flakes(19), -40)], 56),
        "breeze": lambda: write("breeze", [loop("181252", 34, 27, 70, -31)], 96),
        "twigs": lambda: write("twigs", [loop("637566", 21, 23, 150, -31)], 96),
        # The neighborhood.
        "vent": lambda: write("vent", [loop("339322", 14, 13, 60, -30, 1)], 56),
        "talk": talk,
        "laugh": lambda: write("laugh", made.laughs(), 28),
        "sting": lambda: write("sting", made.stings(), 32),
        "song": lambda: write("song", [record("EDIS-SRP-0194-08", 6.5, 122.5), record("loc-jukebox-11978-silent-night-holy-night", 0.2, 114.5),
                                       record("loc-jukebox-10792-the-first-nowell", 0.4, 96.2), record("loc-jukebox-15242-it-came-upon-the-midnight-clear", 0.3, 94.4)], 18),
        "clock": lambda: write("clock", pieces("434841", [(i + 0.665, i + 0.9) for i in (10, 11, 12, 14, 25, 26, 28, 30, 32, 34)], 300, 0.004, 0.06, -30), 56),
        "swing": lambda: write("swing", pieces("320479", [(1.62, 2.3), (4.3, 4.95), (14.33, 14.95), (16.78, 17.45), (19.27, 19.98), (0.42, 0.9), (2.97, 3.4), (8.0, 8.42), (13.05, 13.45)], 480, 0.06, 0.16, -26, 7500), 56,
                                 [{"back": i > 4} for i in range(9)]),
        "lap": lambda: write("lap", [seam(made.lap(passband(load("698992", 4, 19), 260, "high")), -30)], 56),
        "horn": lambda: write("horn", pieces("574427", [(0.42, 7.6)], 190, 0.05, 0.7, -24, 1500) + pieces("841541", [(2.1, 7.4), (11.25, 14.2), (15.4, 18.0), (18.6, 21.9)], 190, 0.08, 1.2, -24, 1500), 32),
        "sleigh": lambda: write("sleigh", [seam(shake("Sleigh Bells/sleighbell1_shake1.wav", 0.7, 3.0), -30), seam(shake("Sleigh Bells/sleighbell2_shake1.wav", 0.9, 3.6), -30)], 72),
        "power": lambda: write("power", [made.thump(), *pieces("139970", [(1.33, 1.9)], 40, 0.002, 0.25, -20), *pieces("131599", [(0.29, 1.1)], 40, 0.004, 0.4, -20),
                                         *pieces("637546", [(0.2, 0.42), (56.9, 57.1), (76.84, 77.05)], 700, 0.004, 0.1, -26)], 72,
                                 [{"what": w} for w in ("thump", "relay", "relay", "tink", "tink", "tink")]),
        # The music.
        "celesta": lambda: write("celesta", [note(f"Vibraphone/Soft Mallets/Vibes_soft_{n}_v2_rr1_Main.wav", 4.4, 90, -22) for n in SOFT.values()], 64, midi(SOFT)),
        "bowed": lambda: write("bowed", [note(f"Vibraphone/Bowed/Vibes_bowed_{n}_rr1_Main.wav", 12.5, 150, -28, 0.4, 3500, (1, 5)) for n in BOWED.values()], 36, midi(BOWED)),
        "chime": lambda: write("chime", [note(f"Hand Chimes/sus_{n}_r01_main.wav", 5.5, 200, -24) for n in CHIME.values()], 48, midi(CHIME)),
    }
    table = json.loads((ROOT / "src/audio/cuts.json").read_text()) if rows else {}
    jobs = {k: v for k, v in jobs.items() if not rows or k in rows}
    if not rows:
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(source, FREESOUND))
    with ThreadPoolExecutor(5) as pool:
        table |= dict(zip(jobs, pool.map(lambda j: j(), jobs.values()), strict=True))
    text = ",\n".join(f'  "{k}": [\n' + ",\n".join(f"    {json.dumps(c)}" for c in v) + "\n  ]" for k, v in table.items())
    (ROOT / "src/audio/cuts.json").write_text("{\n" + text + "\n}\n")
    print(f"all: {sum(p.stat().st_size for p in OUT.glob('*.ogg')) / 1024:.0f} KB")


def shake(path: str, start: float, length: float) -> np.ndarray:
    """A few seconds of shaking, its end run into its beginning over half a second."""
    x = passband(load(path, start, length + 0.5), 900, "high")
    n, m = int(length * SR), int(0.5 * SR)
    ramp = np.linspace(0, np.pi / 2, m)[:, None]
    body = x[:n].copy()
    body[:m] = x[:m] * np.sin(ramp) + x[n : n + m] * np.cos(ramp)
    return body


main()
