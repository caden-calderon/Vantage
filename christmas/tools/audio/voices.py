"""The two voices on the street, as what they come out of: an answering machine with a very small tape in it, and a kitchen radio with a loudspeaker as large as a hand.

They are synthetic: stock voices of ElevenLabs that read what is written in said.json (speak.py). Everything done to them here is what a kitchen, a tape, a wire and a loudspeaker would have done. band.py and night.py play the music.
"""
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import band as players
import made
import night
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve

SR = made.SR
TAKES = Path(__file__).resolve().parents[2] / "out/audio/raw/voice"
HELLO = "her_angela_2"
"""Which take of the greeting: whole, in one breath, and at the age it was read."""
SPEECH = {"snow": "snow_t9", "roads": "roads_t9", "ruth": "ruth_t9", "nurse": "nurse_t8", "piano": "piano_t9", "record": "record_t8", "back": "back_2",
          "hill": "hill_t5", "teacher": "teacher_t5", "supper": "supper_t8", "party": "party_t8", "cupboard": "cupboard_t8"}
band = made.band


def take(name: str, how: str = "anull") -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", TAKES / f"{name}.mp3", "-af", f"aresample={SR},{how}", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32).astype(np.float64)
    loud = np.sqrt(uniform_filter1d(x**2, 960))
    on = np.flatnonzero(loud > 0.02 * loud.max())
    return x[max(0, on[0] - 1500) : on[-1] + 4000]


def pressed(x: np.ndarray, much: float, slow: float = 0.12) -> np.ndarray:
    """Evened out, as a cheap circuit does it: what is soft comes up, and with it the room."""
    e = np.sqrt(uniform_filter1d(x**2, int(slow * SR)))
    top = np.percentile(e, 95)
    return x * (np.maximum(e, 0.06 * top) / top) ** -much


def rung(x: np.ndarray, hz: float, gain: float, wide: float) -> np.ndarray:
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (gain / 20 * np.exp(-((np.log2(np.maximum(f, 1) / hz) / wide) ** 2))), len(x))


def speaks(x: np.ndarray, loud: float) -> np.ndarray:
    """A column, its loudest fifth of a second at so many dB."""
    return (x * 10 ** (loud / 20) / np.sqrt(uniform_filter1d(x**2, SR // 5).max()))[:, None]


def ends(x: np.ndarray, rise: float, fall: float) -> np.ndarray:
    return players.shaped(x, rise, fall)


def hello(name: str = HELLO) -> np.ndarray:
    """Her, two hands from a grille in a kitchen, on a tape that has said it for years."""
    x, rng = take(name), np.random.default_rng(58)
    x = np.concatenate([np.zeros(int(0.35 * SR)), x, np.zeros(int(0.5 * SR))])
    x = x + 0.28 * fftconvolve(x, players.room(0.45, 3600, [(0.0041, 0.5), (0.0073, -0.42), (0.0112, 0.36), (0.0171, 0.3)], 58))[: len(x)]
    x = pressed(band(x, [150, 3500], "band"), 0.45)
    # The spools: slowly in and out of true, and a shiver on top of it.
    t = np.arange(len(x)) / SR
    x = np.interp(t + 0.0011 * np.sin(2 * np.pi * 0.83 * t) + 0.00016 * np.sin(2 * np.pi * 6.7 * t + 1), t, x)
    x = np.tanh(2.2 * x / np.percentile(np.abs(x), 99.5)) / 2.2
    x += 0.011 * band(rng.normal(size=len(x)), [500, 5200], "band", 1) * (1 + 0.15 * np.sin(2 * np.pi * 0.83 * t))
    return ends(rung(band(x, [190, 3700], "band"), 1500, 2.5, 0.9), 0.02, 0.05)


def wire(x: np.ndarray) -> np.ndarray:
    """What a telephone lets through."""
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(np.fft.rfft(x) / np.sqrt(1 + (320 / np.maximum(f, 1)) ** 6) / np.sqrt(1 + (f / 3100) ** 10) * (1 + 0.8 * np.exp(-(((f - 1600) / 600) ** 2))), len(x))


def nobody(coin: np.ndarray, hook: np.ndarray, boots: list[np.ndarray]) -> np.ndarray:
    """Somebody has rung from out of doors and says nothing: snow, and a lamp over him. His money runs through; and then he hangs up."""
    rng, n = np.random.default_rng(12), int(10.6 * SR)
    t = np.arange(n) / SR
    hush = wire(np.fft.irfft(np.fft.rfft(rng.normal(size=n)) / np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / SR), 200)), n))
    hush /= np.sqrt(np.mean(hush**2))
    # Snow is not heard: any hiss of flakes on a wire is taken for rain. What is left is the wire's own breath, dull, coming and going.
    hush = band(hush, 1100, "low", 1)
    slow = np.interp(t, np.linspace(0, t[-1], 9), rng.uniform(0.6, 1.25, 9))
    lamp = sum(m * np.sin(2 * np.pi * h * t + h) for h, m in ((360, 1.0), (480, 0.7), (600, 0.45), (720, 0.5), (960, 0.25), (1200, 0.15))) * (1 + 0.12 * np.sin(2 * np.pi * 0.31 * t))
    x = 0.0022 * hush * slow + 0.0022 * wire(lamp) * (0.55 + 0.45 * np.interp(t, np.linspace(0, t[-1], 40), rng.uniform(0, 1, 40)))
    # It opens with the crackle of a relay.
    x *= np.clip(t / 0.05, 0, 1)
    # He stands there: twice a boot shifts in the snow. No breath, and no sleeve either: one takes that for a breath.
    for what, at, loud in ((boots[0], 2.7, 0.12), (boots[1], 3.25, 0.085)):
        y = wire(what[:, 0])
        i = int(at * SR)
        x[i : i + len(y)] += loud * ends(y, 0.006, 0.1) / np.abs(y).max()
    for what, at, loud in ((coin, 5.6, 0.16), (hook, 8.2, 0.42)):
        y = np.tanh(2 * wire(np.concatenate([what[:, 0], np.zeros(4800)])) / np.abs(what).max()) * loud
        i = int(at * SR)
        x[i : i + len(y)] += y[: n - i]
    over = int((8.2 + len(hook) / SR + 0.02) * SR)
    # What is left when nobody is there any more is only the machine's own breath.
    x[over:] = 0.0022 * band(rng.normal(size=n - over), [500, 4000], "band", 1)
    return ends(rung(x, 1500, 4, 0.9), 0.01, 0.1)


def machine(piece: Callable[[str, float, float], np.ndarray], boots: list[np.ndarray]) -> list[tuple[str, np.ndarray]]:
    """`piece` cuts a stretch out of a recording."""
    t = np.arange(int(0.95 * SR)) / SR
    tone = ends(sum(m * np.sin(2 * np.pi * h * 1012 * t) for h, m in ((1, 1.0), (2, 0.06), (3, 0.11))), 0.006, 0.012)
    said = hello()
    return [("on", speaks(piece("574665", 2.36, 2.5)[:, 0], -34)), ("off", speaks(piece("574665", 58.97, 59.14)[:, 0], -33)), ("hello", speaks(said, -18)), ("tone", speaks(tone, -22)),
            ("nobody", (lambda x: x * 0.2 / np.abs(x).max())(nobody(piece("483338", 10.33, 11.6), piece("483338", 22.38, 22.95), boots))[:, None])]


def lines(name: str) -> list[np.ndarray]:
    """What was said in one go, cut where a new line begins in the text."""
    told = json.loads((TAKES / f"{name}.json").read_text())
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", TAKES / f"{name}.mp3", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x, out, at = np.frombuffer(raw, np.float32).astype(np.float64), [], 0
    begins, over = told["character_start_times_seconds"], told["character_end_times_seconds"]
    for line in told["text"].split("\n\n"):
        a, b = begins[at], over[at + len(line) - 1]
        after = begins[at + len(line) + 2] if at + len(line) + 2 < len(begins) else b + 0.3
        out.append(ends(x[int(max(0, a - 0.04) * SR) : int(min(b + 0.18, (b + after) / 2 + 0.05) * SR)], 0.01, 0.05))
        at += len(line) + 2
    return out


OFF_HOOK = "intercept_t1"


def offhook() -> list[tuple[str, np.ndarray]]:
    """What a telephone says when its receiver has been lying beside it for hours, out of a plate as large as a coin: a recording, twice; and the tone that is to be heard across a room."""
    x = pressed(take(OFF_HOOK), 0.4)
    # Played by a machine that has played it a hundred thousand times.
    said = np.tanh(2.6 * wire(x) / np.percentile(np.abs(x), 99.5)) / 2.6
    said = said + 0.004 * wire(np.random.default_rng(3).normal(size=len(said)))
    t = np.arange(int(0.2 * 34 * SR)) / SR
    howl = sum(np.sin(2 * np.pi * h * t) for h in (1400, 2060, 2450, 2600)) * uniform_filter1d((t % 0.2 < 0.1).astype(float), 200)
    tin = lambda y: rung(band(y, [500, 3000], "band"), 2000, 5, 0.5)
    return [("said", speaks(ends(tin(said), 0.02, 0.05), -22)), ("howl", speaks(ends(tin(howl), 0.01, 0.004), -26))]


DISPATCHER, CREW = "disp_t7", "crew_t7"
CALLS = {"down": "d0 c0 d1 c1 d2 c2 d3 c3 d4", "in": "c4 d5 c5 d6 c6"}
"""Who says which of his lines, in order. The first before anybody has come from the branch, the second when he is in the house."""


def branch(d: str = DISPATCHER, c: str = CREW) -> list[tuple[str, np.ndarray]]:
    """Two men on a railway's own wavelength, which gets into any set that stands near a signal: one at a desk, one in a cab at the end of the reach of it."""
    said, rng = {"d": lines(d), "c": lines(c)}, np.random.default_rng(207)
    out = []
    for name, order in CALLS.items():
        parts = []
        for word in order.split():
            far, x = word[0] == "c", said[word[0]][int(word[1:])]
            # Nobody waits for the key to be down before he speaks, nor lets go of it at once.
            late = int(rng.uniform(0.0, 0.09) * SR)
            x = np.concatenate([np.zeros(int(rng.uniform(0, 0.3) * SR)), x[late:], np.zeros(int(rng.uniform(0.02, 0.45) * SR))])
            n = len(x)
            x = np.tanh((3.2 if far else 2.4) * band(x, [420, 2500 if far else 2900], "band", 3) / np.percentile(np.abs(x), 99))
            hiss = band(rng.normal(size=n), [500, 3800], "band", 1)
            hiss /= np.sqrt(np.mean(hiss**2))
            # The far one comes and goes behind the hills.
            t = np.linspace(0, 1, n)
            lost = np.clip(np.interp(t, np.linspace(0, 1, 5 + n // 9000), rng.uniform(-0.25, 0.6, 5 + n // 9000)), 0, 0.55) if far else np.full(n, 0.05)
            y = ends(x * (1 - 0.55 * lost) * 0.5 + 0.1 * hiss * (0.35 + 1.4 * lost), 0.004, 0.004)
            # Letting go of the key: the set roars until it notices.
            tail = rng.normal(size=int(rng.uniform(0.05, 0.34 if far else 0.13) * SR))
            y = np.concatenate([y, ends(band(tail, [600, 4200], "band", 1) * rng.uniform(0.2, 0.42), 0.002, 0.03)])
            wait = {"c0": 1.3, "c1": 0.5, "d2": 1.7, "c2": 0.9, "d3": 1.9, "c3": 0.4, "d4": 1.2, "d5": 0.8, "c5": 1.4, "d6": 0.7, "c6": 0.5}.get(word, 0.6)
            parts += [np.zeros(int(wait * SR)), y]
        x = np.concatenate(parts[1:])
        # Between two words the wavelength is not silent, only empty.
        x += 0.02 * band(rng.normal(size=len(x)), [500, 3000], "band", 1) * np.interp(np.linspace(0, 1, len(x)), np.linspace(0, 1, 40), rng.uniform(0.3, 1.6, 40))
        out.append((name, speaks(rung(ends(x, 0.05, 0.1), 1500, 4, 0.8), -20)))
    return out


TAPE = {n: f"tape_marv_{n}_t{i}" for n, i in (("morning", 1), ("easel", 4), ("plants", 4), ("stove", 7), ("cups", 4), ("night", 2), ("side", 8))}


def flat(x: np.ndarray, seed: int, keys: list[np.ndarray] | None = None) -> np.ndarray:
    """A flat recorder on a kitchen table, its own microphone in its own case, two hands from him; and its own loudspeaker years after. `keys`: the one that was pressed down before he spoke and the one after."""
    rng = np.random.default_rng(seed)
    if keys:
        gap = lambda s: np.zeros(int(s * SR))
        loud = np.percentile(np.abs(x), 99.5)
        x = np.concatenate([keys[0] / np.abs(keys[0]).max() * loud * 0.5, gap(rng.uniform(0.35, 0.7)), x, gap(rng.uniform(0.25, 0.6)), keys[1] / np.abs(keys[1]).max() * loud * 0.6, gap(0.05)])
    x = x + 0.32 * fftconvolve(x, players.room(0.5, 3200, [(0.0034, 0.5), (0.0069, -0.4), (0.0118, 0.36), (0.0178, 0.28)], 72))[: len(x)]
    # It listens harder the less there is to hear: between two sentences the kitchen comes up.
    x = pressed(band(x, [140, 4300], "band"), 0.4, 0.2)
    t = np.arange(len(x)) / SR
    x = np.interp(t + 0.0016 * np.sin(2 * np.pi * 0.61 * t + seed) + 0.00022 * np.sin(2 * np.pi * 5.3 * t), t, x)
    x = np.tanh(1.9 * x / np.percentile(np.abs(x), 99.6)) / 1.9
    x += 0.004 * band(rng.normal(size=len(x)), [150, 1800], "band", 1)
    return ends(rung(band(x, [210, 4000], "band"), 1100, 3.5, 0.8), 0.01, 0.03)


def tape(piece: Callable[[str, float, float], np.ndarray]) -> list[tuple[str, np.ndarray]]:
    keys = [piece("574665", 2.36, 2.5)[:, 0], piece("574665", 1.78, 1.92)[:, 0]]
    out = [(n, speaks(flat(take(which), 40 + i, keys), -19)) for i, (n, which) in enumerate(TAPE.items())]
    # What runs under all of it as long as there is current: blank tape over the head, and a motor as large as a cotton reel. It closes on itself.
    n = 6 * SR
    f, rng = np.fft.rfftfreq(n, 1 / SR), np.random.default_rng(73)
    hiss = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * (f > 300) / (1 + (f / 5200) ** 4) * np.sqrt(1 + f / 2500), n)
    t = np.arange(n) / SR
    motor = sum(m * np.sin(2 * np.pi * h * t + h) for h, m in ((118, 0.5), (236, 1.0), (354, 0.35), (708, 0.3), (1180, 0.12))) * (1 + 0.15 * np.sin(2 * np.pi * 2.5 * t))
    x = hiss / np.sqrt(np.mean(hiss**2)) + 0.5 * motor
    g = int(0.08 * SR)
    x = np.concatenate([x[-g:], x, x[:g]]) * 10 ** (-41 / 20)
    return [*out, ("run", x[:, None]), ("key", speaks(piece("574665", 58.97, 59.14)[:, 0], -30))]


def small(x: np.ndarray, seed: int) -> np.ndarray:
    """From a mast some miles off, through a thumb's width of dial and a loudspeaker in a plastic box."""
    x = band(x, [150, 4600], "band")
    x = np.tanh(1.7 * x / np.percentile(np.abs(x), 99.7)) / 1.7
    x += 0.0016 * band(np.random.default_rng(seed).normal(size=len(x)), [400, 4200], "band", 1)
    return rung(rung(x, 420, 3.5, 0.5), 2300, 3, 0.6)


def speech(name: str) -> np.ndarray:
    x = take(SPEECH[name])
    # He sits close to it. The breath he lets go of between two sentences is turned down, as a gate on the desk does it.
    e = np.sqrt(uniform_filter1d(band(x, [150, 1200], "band") ** 2, int(0.06 * SR)))
    gate = uniform_filter1d(np.clip(e / np.percentile(e, 90) / 0.2, 0.07, 1), int(0.05 * SR))
    x = pressed(x * gate, 0.35, 0.3)
    return ends(small(np.concatenate([np.zeros(int(0.1 * SR)), x, np.zeros(int(0.2 * SR))]), 7), 0.03, 0.15)


def radio() -> list[tuple[str, np.ndarray]]:
    return [(n, speaks(speech(n), -19)) for n in SPEECH] + [("music", speaks(ends(small(x, 9 + i), 0.02, 2), -22)) for i, x in enumerate(night.records())]
