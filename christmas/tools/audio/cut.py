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

import band as players
import made
import booth
import breaths
import numpy as np
import rails
import santa
import voices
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
    "172404": 2814100, "732880": 1544275, "387896": 2341984, "320479": 4834203, "434841": 1738686, "574427": 97550, "574665": 97550, "483338": 2524442, "344433": 3278936, "513776": 1654547, "320912": 2636846, "71273": 71257, "856380": 10427641, "383774": 7146007, "535629": 2535988, "481935": 2524442, "495645": 1380624, "841541": 6998158,
    "637566": 612689, "339322": 1154439, "139970": 968325, "131599": 823769, "637546": 612689, "698992": 4452941,
    # The camcorder.
    "118210": 2043421, "104816": 71257, "762652": 720593, "447889": 1637116, "676889": 7680896,
    # The house one can walk into, and what goes on behind other people's windows.
    "732573": 15889796, "798870": 3821443, "543685": 9250976, "546826": 2247456, "555868": 9250976, "452630": 612689, "837350": 11027614,
    "877268": 1501590, "843351": 11069322, "502504": 4921277, "506665": 4921277, "502511": 4921277, "822745": 9250976, "732788": 5610899, "260806": 4858376,
    "838458": 1882330, "382616": 7094269, "721495": 2381713, "451212": 612689,
    # The grandmother's house.
    "413475": 7723777, "104370": 179538, "144267": 2580450, "500545": 2535988, "471160": 9938764, "727387": 14889307,
    # Who calls from up there, a dog that hears the street go dark, and what the frost does to trees.
    "876604": 19482572,
    # The party, the teachers, the back yards and the lamp on the camcorder.
    "775018": 13973196, "389425": 5103176, "452571": 612689, "581669": 7807217, "791970": 7813, "410559": 7122722, "540889": 4844765, "425467": 4437940, "750171": 5109200, "323626": 5503971, "346776": 5690194, "137393": 2507354,
    # A man who breathes, others who run, cough and sniff.
    "371173": 3706809, "427365": 2188, "538870": 6801313, "701403": 5289203, "125418": 2268347, "412854": 7386498, "445975": 9159316,
    # A tin train pushed over its track.
    "335376": 1433145,
    "555191": 4474247, "465053": 3765329, "862995": 15375955, "733608": 2853872, "369982": 1196518, "626660": 10360787, "516904": 2247456, "164472": 2104797, "221174": 2121868, "456433": 3902754, "481969": 10201334,
}
# Items of archive.org, and the file in each.
SONGS = {
    "EDIS-SRP-0194-08": "EDIS-SRP-0194-08.mp3",
    "loc-jukebox-11978-silent-night-holy-night": "jukebox-11978_silent-night-holy-night.mp3",
    "loc-jukebox-10792-the-first-nowell": "jukebox-10792_the-first-nowell.mp3",
    "loc-jukebox-15242-it-came-upon-the-midnight-clear": "jukebox-15242_it-came-upon-the-midnight-clear.mp3",
}
VCSL = "https://raw.githubusercontent.com/sgossner/VCSL/master/Idiophones/Struck Idiophones/"
KNIGHT = "Upright Piano, Knight/Sustains/Player_"
"""An upright by Knight in the same library, under its strings; every name an octave under what it sounds."""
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
        path, url = RAW / name.replace("/", "_").replace(" ", "").replace("#", "s"), urllib.parse.quote((VCSL.replace("Idiophones/Struck Idiophones", "Chordophones/Zithers") if name.startswith(KNIGHT) else VCSL) + name, safe=":/,")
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


def footsteps(name: str, start: float, length: float, count: int, span: tuple[float, float], drop: float = 27, high: float = 55, fall: float = 0.09, target: float = -26) -> list[np.ndarray]:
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
        out.append(cut * 10 ** ((target - presence(cut)) / 20))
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


def loop(name: str, start: float, length: float, high: float, target: float, channels: int = 2, low: float = 0) -> np.ndarray:
    """A stretch whose end runs into its beginning."""
    over = 3.0
    x = passband(load(name, start, length + over + 0.1, channels), high, "high")
    if low:
        x = passband(x, low, "low")
    n, m = int(length * SR), int(over * SR)
    assert len(x) >= n + m, f"{name} is too short"
    ramp = np.linspace(0, np.pi / 2, m)[:, None]
    body = x[:n].copy()
    body[:m] = x[:m] * np.sin(ramp) + x[n : n + m] * np.cos(ramp)
    # Slow swells are levelled out: the page makes its own gusts.
    e = fftconvolve(np.tile(np.mean(passband(body, 200, "high") ** 2, axis=1), 3), np.hanning(2 * SR) / SR, "same")[n : 2 * n]
    body *= (np.sqrt(np.mean(e)) / np.sqrt(e))[:, None] ** 0.8
    return seam(body, target)


def chain(name: str, spans: list[tuple[float, float]], over: float, high: float, target: float, low: float = 9000) -> np.ndarray:
    """Stretches of the same thing, each run into the next and the last into the first."""
    x = passband(passband(load(name), high, "high", 3), low, "low")
    m = int(over * SR)
    ramp = np.linspace(0, np.pi / 2, m)[:, None]
    parts = [x[int(a * SR) : int(b * SR)] for a, b in spans]
    parts = [p / np.sqrt(np.mean(p**2)) for p in parts]
    body = np.concatenate([np.concatenate([p[:m] * np.sin(ramp) + before[-m:] * np.cos(ramp), p[m:-m]]) for before, p in zip([parts[-1], *parts], parts, strict=False)])
    return seam(body, target)


def turning(name: str, start: float, turns: int, high: float, target: float) -> np.ndarray:
    """A record that has run out, cut to whole turns, so that its click keeps time across the seam."""
    x = passband(load(name, start, 1.9 * (turns + 1)), high, "high")
    e = level(passband(x, [600, 6000], "band"), 6)
    e = np.clip(e - np.median(e), 0, None)
    lags = np.arange(1650, 1900)
    turn = lags[int(np.argmax([np.dot(e[:-lag], e[lag:]) for lag in lags]))] / 1000
    n, m, first = int(turns * turn * SR), int(0.3 * SR), int(np.argmax(e[: int(turn * 1000)]) + 900) * 48
    print(f"{name}: a turn takes {turn:.3f} s")
    ramp = np.linspace(0, np.pi / 2, m)[:, None]
    body = x[first : first + n].copy()
    body[:m] = body[:m] * np.sin(ramp) + x[first + n : first + n + m] * np.cos(ramp)
    return seam(body, target)


WHINE = {1798: -9, 1978: -6, 1618: -5, 2158: -5, 1079: -4}
"""The notes its drum sings, thirty turns a second and what goes with them, in Hz, and by how many decibels each is held down."""


def transport() -> np.ndarray:
    """A camcorder's own noise as its own microphone took it down, with the clatter of a second one's tape under it."""
    a, b = loop("762652", 20, 11, 140, -30, 1), loop("447889", 13, 11, 300, -30, 1, 7000)
    # The mains got into the recording; none does into a battery.
    f = np.fft.rfftfreq(len(a), 1 / SR)
    z = np.fft.rfft(a[:, 0])
    for k in range(1, 40):
        z[np.abs(f - 60 * k) < 0.8] *= 0.12
    # What wearies the ear of it is not its breath but the notes its bearings sing.
    for note, much in WHINE.items():
        z *= 1 - (1 - 10 ** (much / 20)) * np.exp(-(((f - note) / 9) ** 2))
    return np.fft.irfft(z, len(a))[:, None] + 0.5 * b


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


def scattered(x: np.ndarray, fades: float, bright: float, seed: int) -> np.ndarray:
    """What is left of a sound that a hundred thousand flakes, or as many twigs, have passed on: it swells instead of beginning, and its end runs out. fades: seconds to a third."""
    n = int(6 * fades * SR)
    t = np.arange(n) / SR
    grain = passband(np.random.default_rng(seed).normal(size=(n, 1)), bright, "low", 1) * (np.exp(-t / fades) * (1 - np.exp(-t / (0.22 * fades))))[:, None]
    y = fftconvolve(x, grain / np.sqrt(np.sum(grain**2)), axes=0)
    return fade(y, 0.002, 0.9 * fades)


def even(x: np.ndarray, target: float, band: tuple[float, float]) -> np.ndarray:
    """The loudest fifth of a second of it in that band at so many dB."""
    return x * 10 ** ((target - float(level(passband(x, list(band), "band"), 200).max())) / 20)


LAUGHS = [("876604", 56.9, 1.85), ("876604", 0.42, 2.5), ("876604", 25.75, 2.2), ("876604", 88.45, 1.95)]
"""Three, five, two and a long one, and five that run down: no two flights need call alike."""
BODY = {"rate": 0.6, "size": 0.87, "chest": 0.45, "breath": 0.2, "press": 6}


def calling(laughs: list[tuple[str, float, float]] = LAUGHS, body: dict[str, float] = BODY) -> list[np.ndarray]:
    """Whole laughs of one big old man: as they come down through a hundred metres of snow, and then as the woods give them back."""
    near, late = [], []
    for i, (name, start, length) in enumerate(laughs):
        x = fade(santa.laugh(load(name, start, length)[:, 0], **body, seed=80 + i)[:, None], 0.02, 0.12)
        x = passband(x, 62, "high")
        around = scattered(x, 0.05, 1800, i)
        soft = 0.16 * around
        soft[: len(x)] += x
        near.append(even(fade(soft, 0.01, 0.2), -17, (85, 1500)))
        late.append(even(scattered(x, 0.42, 720, 20 + i), -22, (85, 1500)))
    return near + late


PARTY = ROOT / "out/audio/band"


def dance(which: str) -> np.ndarray:
    """The tune at the party, from its beginning to its beginning (tools/audio/band.py). Its parts are kept, since they take a few minutes."""
    missing = [n for n in players.PARTS if not (PARTY / f"{n}.npy").exists()]
    if missing:
        players.make(missing, PARTY)
    x = players.mix(PARTY)[which][:, None]
    return seam(np.tanh(x / np.percentile(np.abs(x), 99.95) * 1.1), -21)


def guests() -> list[tuple[str, np.ndarray]]:
    """What has just been touched at the party: a pan, its lid going round until it lies, ice in a tub, a glass, a chair; and the photographer's lamp with its whine, and the motor that pushes a picture out."""
    out = [("pan", x) for x in pieces("389425", [(3.26, 3.95)], 90, 0.002, 0.25, -24)] + [("lid", x) for x in pieces("775018", [(11.2, 16.0)], 160, 0.003, 0.5, -27)]
    out += [("ice", x) for x in pieces("452571", [(0.93, 1.6), (2.7, 3.3), (4.15, 4.8), (7.0, 7.85), (10.17, 10.8)], 200, 0.003, 0.2, -27)]
    out += [("glass", x) for x in pieces("581669", [(2.22, 2.7), (7.47, 8.05), (11.2, 11.7)], 130, 0.002, 0.2, -28)] + [("chair", x) for x in pieces("791970", [(8.1, 9.1)], 80, 0.05, 0.3, -27)]
    flash = pieces("410559", [(0.0, 2.6)], 120, 0.001, 0.3, -25)[0]
    # The pop is the photograph; the whine after it is only the lamp getting its breath back.
    flash = passband(flash, 6500, "low", 1) * (0.1 + 0.9 * np.exp(-np.arange(len(flash)) / SR / 0.06))[:, None]
    return [*out, ("flash", flash)] + [("motor", x) for x in pieces("540889", [(14.8, 16.75)], 120, 0.01, 0.08, -26)]


def study() -> list[tuple[str, np.ndarray]]:
    """The two teachers': leaves turned, half a second of a nib, a tall clock (an old one at a little over half its speed: a longer pendulum in a larger case), and the bookcase."""
    out = [("page", x) for x in pieces("425467", [(6.95, 8.35), (21.6, 23.0), (27.7, 29.1)], 180, 0.05, 0.2, -30)] + [("pen", x) for x in pieces("750171", [(44.08, 44.83)], 900, 0.01, 0.02, -30)]
    old = passband(load("323626"), 420, "high", 3)[:, 0]
    for what, a, b in (("tick", 5.03, 5.42), ("tock", 5.45, 5.98)):
        x = old[int(a * SR) : int(b * SR)]
        x = np.interp(np.arange(0, len(x) - 1, 0.56), np.arange(len(x)), x)[:, None]
        # Behind it a case of oak as tall as a man.
        ring = np.arange(int(0.2 * SR)) / SR
        wood = sum(m * np.exp(-ring / d) * np.sin(2 * np.pi * f * ring) for f, d, m in ((142, 0.035, 1.0), (231, 0.022, 0.6), (388, 0.012, 0.35)))
        body = fftconvolve(x[:, 0], wood)[: len(x)][:, None]
        out.append((what, even(fade(x + body * 0.9 * np.abs(x).max() / np.abs(body).max(), 0.001, 0.15), -27, (100, 3000))))
    n = int(4.3 * SR)
    door = np.zeros((n, 1))

    def lay(x: np.ndarray, at: float, loud: float) -> None:
        i = int(at * SR)
        x = x[: n - i] / np.abs(x).max() * 10 ** (loud / 20)
        door[i : i + len(x)] += x

    # A catch lets go; three hundred books begin to move on one small wheel; oiled iron gives a little; and wood comes to rest on felt.
    lay(pieces("555191", [(12.42, 12.85)], 120, 0.002, 0.2, -26)[0], 0.0, -9)
    roll = passband(load("346776", 39.3, 3.6), [60, 1500], "band")
    lay(fade(roll, 0.7, 1.0), 0.35, -8)
    creak = load("137393", 8.1, 0.95)
    creak = np.interp(np.arange(0, len(creak) - 1, 0.55), np.arange(len(creak)), creak[:, 0])[:, None]
    lay(fade(passband(creak, [180, 2600], "band"), 0.15, 0.6), 0.9, -13)
    lay(fade(passband(load("346776", 51.35, 0.7), [50, 420], "band"), 0.02, 0.4), 3.35, -6)
    return [*out, ("case", even(fade(door, 0.002, 0.3), -24, (90, 2000)))]


def yard() -> list[tuple[str, np.ndarray]]:
    """Behind the houses. The wind on the wires of an old piano's frame: nobody strikes them, so they swell; low ones of the Knight, pulled down to where he keeps them. Paper that shakes, a rope, a chain, ice that gives, and the switch of a lamp."""
    out: list[tuple[str, np.ndarray]] = []
    for name in ("vl1_rr1_C#1", "vl1_rr1_G0", "vl1_rr1_D#1"):
        x = load(f"{KNIGHT}{name}.wav", 0, 9)
        x = passband(passband(x, 1700, "low"), 45, "high")
        t = np.arange(len(x)) / SR
        # The wind does not let go at once either; a second wire beside it is not quite in tune.
        slow = np.interp(np.arange(0, len(x) - 1, 1.0021), np.arange(len(x)), x[:, 0])
        y = x[: len(slow), 0] + 0.7 * slow
        y *= (1 - np.exp(-((t[: len(y)] / 0.9) ** 2))) * (1 + 0.8 * np.clip(t[: len(y)] / 3, 0, 1))
        out.append(("harp", even(fade(y[:, None], 0.05, 3.5), -27, (60, 1200))))
    out += [("paper", x) for x in pieces("465053", [(9.1, 10.6), (11.1, 12.7), (15.1, 15.6)], 250, 0.12, 0.35, -29)]
    rope = passband(load("862995"), [500, 6000], "band")
    for a, b in ((15.9, 16.32), (18.78, 19.2), (14.42, 14.85)):
        x = rope[int(a * SR) : int(b * SR), 0]
        out.append(("rope", even(fade(np.interp(np.arange(0, len(x) - 1, 0.5), np.arange(len(x)), x)[:, None], 0.03, 0.12), -28, (250, 3000))))
    out += [("chain", x) for x in pieces("733608", [(2.15, 2.65), (3.95, 4.75), (0.2, 1.2)], 300, 0.02, 0.2, -29)]
    out += [("crack", x) for x in pieces("369982", [(0.47, 0.7), (1.22, 1.42), (1.92, 2.1), (5.43, 5.62)], 90, 0.001, 0.12, -26)]
    return out + [("on", x) for x in pieces("626660", [(6.49, 6.63)], 700, 0.001, 0.04, -27)] + [("off", x) for x in pieces("626660", [(4.2, 4.42)], 700, 0.001, 0.05, -28)]


def told(name: str, a: float, b: float, high: float, fall: float, target: float) -> np.ndarray:
    """A stretch of a sound that was asked for in words (effects.py), where no recording said what it was."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(a), "-t", str(b - a), "-i", voices.TAKES / f"fx_{name}.mp3", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = fade(passband(np.frombuffer(raw, np.float32).astype(np.float64)[:, None], high, "high"), 0.003, fall)
    return x * 10 ** ((target - presence(x)) / 20)


def meanwhile() -> list[tuple[str, np.ndarray]]:
    """In the girl's house, in the room one has just left: paper folded over, scissors laid down, a finger that draws on wet glass (a ring, and a stroke), foil lifted off a plate."""
    out = [("paper", x) for x in pieces("344433", [(3.92, 4.95), (15.14, 16.6)], 160, 0.04, 0.25, -27)] + [("scissors", x) for x in pieces("513776", [(3.7, 4.2)], 90, 0.003, 0.2, -27)]
    out += [("finger", x) for x in pieces("320912", [(25.02, 25.98), (23.08, 23.6)], 500, 0.02, 0.06, -28, 9000)]
    # At the young couple's: a mallet with a sock over its head, a bolt laid in a tin, a mug.
    there = [("mallet", x) for x in pieces("535629", [(8.485, 8.86), (8.91, 9.4)], 70, 0.001, 0.2, -27, 3200)] + [("bolt", x) for x in pieces("481935", [(6.16, 6.62)], 250, 0.004, 0.12, -30)] + [("mug", x) for x in pieces("495645", [(0.0, 0.3)], 110, 0.002, 0.1, -29)]
    # In rooms with next to nothing in them, and heard from another one: more of the room than of the thing.
    bare = players.room(0.75, 2600, [(0.0083, 0.5), (0.0131, -0.45), (0.0194, 0.4), (0.0272, 0.3)], 96)[:, None]
    for what, x in there:
        dry = np.concatenate([x, np.zeros((int(0.7 * SR), 1))])
        wet = fftconvolve(x, bare, axes=0)[: len(dry)]
        y = (0.9 if what == "mallet" else 0.5) * dry
        y[: len(wet)] += wet
        out.append((what, even(fade(y, 0.002, 0.3), -27, (150, 5000))))
    # Overhead at the signalman's: a blanket, and the springs under whoever has turned over.
    out += [("blanket", x) for x in pieces("856380", [(56.9, 60.7)], 90, 0.3, 0.6, -28)] + [("springs", x) for x in pieces("383774", [(17.3, 20.1)], 60, 0.08, 0.5, -27, 2600)]
    out.append(("door", told("door_v3_3", 0.0, 2.88, 90, 0.5, -27)))
    return out + [("foil", x) for x in pieces("71273", [FOIL], 160, 0.03, 0.4, -27)]


FOIL = (8.7, 9.95)


def named(name: str, cuts: list[tuple[str, np.ndarray]], rate: int) -> list[dict]:
    # A blow is all peak: it is turned down until it fits, and said louder where it is played.
    return write(name, [x * min(1, 0.85 / np.abs(x).max()) for _, x in cuts], rate, [{"what": w} for w, _ in cuts])


def frost() -> list[np.ndarray]:
    """A trunk that splits: branches snapped in two, as slow as something a hundred times as heavy, and the woods' short answer."""
    out = []
    for i, (name, a, b, slow) in enumerate((("164472", 0.155, 0.42, 0.5), ("221174", 13.62, 13.98, 0.55), ("221174", 32.96, 33.3, 0.5), ("221174", 37.68, 38.0, 0.6))):
        x = fade(passband(load(name, a, b - a), 140, "high"), 0.001, 0.08)[:, 0]
        x = np.interp(np.arange(0, len(x) - 1, slow), np.arange(len(x)), x)[:, None]
        tail = scattered(x, 0.24, 900, 40 + i)
        y = np.concatenate([x, np.zeros((max(0, len(tail) - len(x)), 1))])
        y[: len(tail)] += 0.3 * tail * np.abs(x).max() / np.abs(tail).max()
        out.append(even(y, -30, (200, 5000)))
    return out


def bell() -> list[np.ndarray]:
    """A telephone of the fifties, two seconds of it three times over, each running out by itself; the last stroke alone, for when it breaks off; and what the woods make of it."""
    rings = pieces("456433", [(a, a + 3.5) for a in (7.262, 13.262, 19.262)], 420, 0.001, 1.3, -24)
    return [*rings, *pieces("456433", [(15.215, 17.1)], 420, 0.002, 1.3, -34), even(scattered(rings[1][: 2 * SR], 0.5, 1500, 61), -30, (400, 3000))]


def toll() -> list[np.ndarray]:
    """The last stroke of the great bell of Eglisau at noon, until nothing is left of it, as miles of falling snow let it through: it swells instead of beginning, and the children who play there afterwards are gone."""
    x = passband(load("481969", 67.17, 17.2), 78, "high")
    near, far = passband(x, 1100, "low"), passband(x, 430, "low")
    late = np.clip((np.arange(len(x)) / SR - 3) / 4, 0, 1)[:, None]
    x = near * (1 - late) + far * late
    soft = 0.6 * x + 0.8 * scattered(x, 0.16, 700, 71)[: len(x)]
    return [even(fade(soft, 0.03, 5.5), -20, (85, 900))]


def tuning() -> list[np.ndarray]:
    """The note he is at (C6) and the one below it, a single string of each; and the blows, which are real: key, hammer and case of the Knight, without its strings."""
    high = made.wire(1046.5, 0.0029, [(0, 12.5), (-19, 16), (-29, 23), (-40, 28), (-51, 34)], 6.5)
    low = made.wire(523.25, 0.00095, [(0, 11), (-19, 8), (-25, 11), (-33, 14), (-39, 16), (-51, 22)], 7)
    out = [high * 0.11, low * 0.11]
    # As loud against the strings as they were: the level of the first partial, dB, a moment after each blow.
    for name, note, level_ in (("vl1_rr1_C#5", 1117, -40), ("vl1_rr1_D#5", 1250, -38), ("vl2_rr1_C#5", 1117, -27), ("vl1_rr1_B4", 993, -38), ("vl1_rr1_C#4", 555.7, -26)):
        x = load(f"{KNIGHT}{name}.wav", 0, 0.6)
        knock = passband(x, note * 0.5, "low", 6)
        click = fade(passband(x, 7600, "high", 4)[: int(0.03 * SR)], 0.0002, 0.02)
        knock[: len(click)] += click
        out.append(fade(passband(knock, 55, "high"), 0.001, 0.3) * 0.11 / 10 ** ((level_ + 3) / 20))
    return out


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
        "breath": lambda: (lambda all_: write("breath", [x for _, x in all_], 40, [w for w, _ in all_]))(breaths.row()),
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
        "lap": lambda: write("lap", [seam(rails.park()[:, None], -30)], 56),
        "rails": lambda: write("rails", [seam(x[:, None], -30) for x in rails.signalman().values()], 56, [{"what": w} for w in ("shelf", "bridge", "trestle")]),
        "horn": lambda: write("horn", pieces("574427", [(0.42, 7.6)], 190, 0.05, 0.7, -24, 1500) + pieces("841541", [(2.1, 7.4), (11.25, 14.2), (15.4, 18.0), (18.6, 21.9)], 190, 0.08, 1.2, -24, 1500), 32),
        "sleigh": lambda: write("sleigh", [seam(shake("Sleigh Bells/sleighbell1_shake1.wav", 0.7, 3.0), -30), seam(shake("Sleigh Bells/sleighbell2_shake1.wav", 0.9, 3.6), -30)], 72),
        "power": lambda: write("power", [made.thump(), *pieces("139970", [(1.33, 1.9)], 40, 0.002, 0.25, -20), *pieces("131599", [(0.29, 1.1)], 40, 0.004, 0.4, -20),
                                         *pieces("637546", [(0.2, 0.42), (56.9, 57.1), (76.84, 77.05)], 700, 0.004, 0.1, -26)], 72,
                                 [{"what": w} for w in ("thump", "relay", "relay", "tink", "tink", "tink")]),
        # The camcorder: its zoom motor outward and back; how it starts, stops and strikes the end; the focus; the drum; being taken up and put down.
        "zoom": lambda: write("zoom", [chain("118210", [(0.6, 2.5), (9.0, 11.8), (16.7, 19.5)], 0.35, 210, -30), chain("118210", [(5.0, 7.7), (12.75, 15.45), (20.3, 23.0)], 0.35, 210, -30)], 40),
        "gear": lambda: write("gear", pieces("118210", [(4.715, 4.86), (8.565, 8.7), (16.27, 16.42)], 200, 0.004, 0.05, -28, 7500) + pieces("118210", [(7.83, 7.95), (11.88, 12.0), (15.55, 15.67)], 200, 0.01, 0.05, -30, 7500)
                               + pieces("118210", [(3.66, 4.17)], 200, 0.004, 0.08, -28, 7500) + [made.stop()], 48, [{"what": w} for w in ("start",) * 3 + ("stop",) * 3 + ("slip", "end")]),
        "focus": lambda: write("focus", pieces("104816", [(2.52, 2.61), (2.62, 2.71), (2.73, 2.82), (2.83, 2.92), (4.82, 4.92), (4.97, 5.06), (5.1, 5.19), (5.23, 5.32), (5.84, 5.93), (5.95, 6.04), (9.72, 9.81), (9.82, 9.9)], 350, 0.004, 0.025, -30, 6500)
                                + pieces("104816", [(0.33, 0.73), (8.13, 8.71), (9.17, 9.67)], 350, 0.01, 0.04, -30, 6500), 40, [{"what": "tick"}] * 12 + [{"what": "hunt"}] * 3),
        "drum": lambda: write("drum", [transport()], 40),
        "handle": lambda: write("handle", pieces("676889", [(94.12, 95.28), (81.62, 82.25)], 70, 0.01, 0.2, -24, 9000) + pieces("676889", [(83.8, 84.5), (86.95, 87.4), (96.55, 97.3)], 90, 0.04, 0.2, -26, 9000), 56,
                                 [{"what": w} for w in ("up", "down", "grip", "grip", "grip")]),
        # The house: floors, and what a house says to itself.
        "carpet": lambda: write("carpet", footsteps("732573", 2, 15.4, 14, (0.08, 0.6), 24, 60, target=-40), 56),
        "wood": lambda: write("wood", footsteps("798870", 0, 19, 12, (0.12, 0.6), 25, 60, target=-30) + pieces("543685", [(6.79, 7.25), (7.81, 8.28), (8.84, 9.3)], 60, 0.004, 0.1, -30), 64),
        "lino": lambda: write("lino", footsteps("546826", 0.3, 16.3, 13, (0.06, 0.6), 26, 60, target=-30), 64),
        "tile": lambda: write("tile", pieces("555868", [(a - 0.02, a + 0.42) for a in (1.05, 2.1, 3.18, 4.25, 5.37, 6.42, 7.4, 8.37)], 60, 0.006, 0.1, -30), 64),
        "concrete": lambda: write("concrete", footsteps("452630", 108.3, 21, 14, (0.12, 0.62), 25, 60, target=-30), 64),
        "wet": lambda: write("wet", pieces("452630", [(102.15, 102.7), (102.75, 103.2), (103.65, 104.1), (104.4, 104.85), (105.5, 105.95), (106.75, 107.2)], 400, 0.02, 0.15, -28, 8000), 56),
        "drip": lambda: write("drip", pieces("837350", [(a - 0.012, a + 0.075) for a in (21.88, 22.95, 23.98, 24.99, 25.5, 26.02, 26.55, 26.79, 27.05)], 700, 0.004, 0.05, -30, 8000), 48),
        "fridge": lambda: write("fridge", [loop("877268", 26, 9, 85, -36, 1)], 32),
        "blower": lambda: write("blower", [loop("843351", 20, 11, 45, -32, 1)], 40),
        "duct": lambda: write("duct", made.ducts(), 40),
        "creak": lambda: write("creak", pieces("502504", [(0.03, 0.68)], 90, 0.004, 0.2, -26, 6000) + pieces("506665", [(0.04, 0.82)], 90, 0.004, 0.25, -26, 6000) + pieces("502511", [(0.05, 0.92)], 90, 0.01, 0.25, -26, 6000)
                                + pieces("822745", [(3.4, 3.98), (14.79, 15.15), (19.15, 19.42)], 110, 0.02, 0.15, -26, 6000), 48),
        "draft": lambda: write("draft", [loop("732788", 11.4, 13, 90, -34, 1, 5000)], 32),
        "monitor": lambda: write("monitor", [chain("260806", [(8.0, 11.9), (15.1, 18.9)], 0.8, 250, -34, 5200)], 24),
        # The grandmother's: a radiator's vent and its pipe, her refrigerator (as it starts, runs, and shakes itself still), the kettle, what is left of the fire, the telephone.
        "steam": lambda: write("steam", [loop("413475", 18, 14, 700, -36, 1, 9000)], 40),
        "knock": lambda: write("knock", pieces("104370", [(0.235, 0.52), (0.525, 1.1), (1.955, 2.55), (3.0, 3.42), (3.44, 3.86), (3.885, 4.28), (4.3, 6.1)], 60, 0.002, 0.12, -34, 5000), 40),
        "icebox": lambda: write("icebox", [loop("144267", 2.4, 7.4, 55, -36, 1, 6000), *pieces("144267", [(0.06, 1.9)], 55, 0.01, 0.8, -28, 6000), *pieces("144267", [(13.12, 18.6)], 55, 0.25, 1.4, -28, 7000)], 48, [{"what": w} for w in ("run", "start", "stop")]),
        "kettle": lambda: write("kettle", [loop("500545", 46, 15, 170, -36, 1, 7000)], 40),
        "ember": lambda: write("ember", pieces("471160", [(a - 0.012, a + 0.2) for a in (0.355, 0.62, 0.84, 2.71, 3.32, 4.14, 4.5)], 200, 0.004, 0.08, -36, 9000) + pieces("727387", [(7.35, 8.25), (12.3, 13.2), (13.35, 14.3)], 140, 0.03, 0.4, -30, 5000), 48,
                                [{"what": "tick"}] * 7 + [{"what": "fall"}] * 3),
        "line": lambda: write("line", [seam(made.line(), -38)], 32),
        # What passes over in the night, who hears it, and the woods: the frost in the trunks, glass balls that touch, snow on a warm bulb.
        "call": lambda: write("call", calling(), 48, [{"what": w} for w in ("near", "late") for _ in LAUGHS]),
        # The party, that is always next door.
        "disc": lambda: write("disc", [dance("record")], 56),
        "band": lambda: write("band", [dance("band")], 48),
        "tails": lambda: named("tails", [(w, x[:, None]) for w, x in players.tails()], 48),
        "guests": lambda: named("guests", guests(), 56),
        "study": lambda: named("study", study(), 56),
        "yard": lambda: named("yard", yard(), 48),
        "bell": lambda: write("bell", bell(), 56, [{"what": w} for w in ("ring",) * 3 + ("last", "late")]),
        "piano": lambda: write("piano", tuning(), 64, [{"what": w} for w in ("high", "low", *("blow",) * 4, "under")]),
        "stirred": lambda: write("stirred", [even(x, -24, (80, 1500)) for x in made.stirred()], 40),
        "meanwhile": lambda: named("meanwhile", meanwhile(), 48),
        "toll": lambda: write("toll", toll(), 22),
        "dog": lambda: write("dog", pieces("516904", [(0.47, 1.35), (2.04, 2.68), (2.68, 3.6), (4.02, 4.95), (5.52, 6.4), (7.87, 8.9)], 240, 0.02, 0.4, -26, 2600), 32),
        "frost": lambda: write("frost", frost(), 48),
        "glass": lambda: write("glass", made.balls() + made.flakes_on_glass(), 64, [{"what": "ball"}] * 7 + [{"what": "tick"}] * 6),
        # An answering machine in the quiet man's kitchen, and a radio in the young couple's.
        "machine": lambda: named("machine", voices.machine(lambda n, a, b: fade(passband(load(n, a, b - a), 120, "high"), 0.003, 0.03), footsteps("559459", 0, 45, 14, (0.3, 0.6))[2:4]), 40),
        # The payphone: its receiver taken off, and who is on the line.
        "caller": lambda: named("caller", [("lift", pieces("483338", [(5.84, 6.6)], 160, 0.004, 0.08, -26)[0]),
                                           ("line", booth.line(load, KNIGHT, pieces("434841", [(i + 0.665, i + 0.9) for i in (10, 11, 12, 14)], 300, 0.004, 0.06, -30), footsteps("798870", 0, 19, 12, (0.12, 0.6), 25, 60, target=-30), pieces("483338", [(22.38, 22.95)], 120, 0.003, 0.05, -26)[0])[:, None])], 40),
        # The grandmother's receiver, off its hook; and a branch line that is not there any more, on the signalman's radio.
        "offhook": lambda: named("offhook", voices.offhook(), 32),
        "branch": lambda: named("branch", voices.branch(), 32),
        "tape": lambda: named("tape", voices.tape(lambda n, a, b: fade(passband(load(n, a, b - a), 120, "high"), 0.003, 0.03)), 32),
        "night": lambda: named("night", voices.radio(), 28),
        # Behind other people's windows.
        "runout": lambda: write("runout", [turning("838458", 20, 7, 110, -36)], 40),
        "fire": lambda: write("fire", [loop("382616", 9, 24, 130, -33, 1, 7000)], 40),
        "static": lambda: write("static", [chain("721495", [(0.4, 6.8)], 1.0, 200, -34)], 32),
        # A freight train miles off, without its horn.
        "rumble": lambda: write("rumble", [loop("451212", 97, 36, 28, -44, 1, 260)], 20),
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


if __name__ == "__main__":
    main()
