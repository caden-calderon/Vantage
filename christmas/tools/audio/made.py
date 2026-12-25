"""Sounds made from nothing, because no free recording has them: a television through a wall, flakes on a hood, a toy train, a transformer giving up.

Every television voice here is a throat worked out from formants, saying syllables in no language; the laughter is fifty of them. Nobody is quoted.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

SR = 48000

# First four formants, Hz, of a man's vowels.
VOWELS = np.array([[730, 1090, 2440, 3400], [530, 1840, 2480, 3500], [390, 1990, 2550, 3600], [270, 2290, 3010, 3700], [570, 840, 2410, 3300], [440, 1020, 2240, 3300], [300, 870, 2240, 3200], [640, 1190, 2390, 3400], [490, 1350, 1690, 3300], [500, 1500, 2500, 3500]], float)
WIDE = np.array([80, 100, 140, 220], float)
# Pitch in Hz, how much longer the throat of a grown man is than theirs, syllables a second, how far the pitch swings.
SPEAKERS = [(112, 1.0, 4.9, 0.38), (204, 1.16, 5.0, 0.42), (92, 0.97, 3.8, 0.28), (131, 1.03, 5.6, 0.5)]


def band(x: np.ndarray, freq: float | list[float], kind: str, order: int = 2) -> np.ndarray:
    return sosfiltfilt(butter(order, freq, kind, fs=SR, output="sos"), x, axis=0)


def throat(pitch: np.ndarray, formants: np.ndarray, rate: int) -> np.ndarray:
    """A voice as the sum of its overtones, each as loud as the mouth lets it through. `formants` is 4 by samples."""
    turn = 2 * np.pi * np.cumsum(pitch) / rate
    out = np.zeros(len(pitch))
    for k in range(1, int(4200 / pitch.min()) + 1):
        f = k * pitch
        # What the vocal cords give, falling 12 dB an octave, less what the lips add back.
        loud = 1 / (1 + (f / 260) ** 1.1)
        for n in range(4):
            c, w = formants[n], WIDE[n]
            loud = loud * c**2 / np.sqrt((c**2 - f**2) ** 2 + (w * f) ** 2)
        out += np.where(f < 4400, loud, 0) * np.sin(k * turn + 0.7 * k * k)
    return out


def say(rng: np.random.Generator, who: int, syllables: int) -> np.ndarray:
    base, size, pace, swing = SPEAKERS[who]
    rate = 12000
    lengths = rng.lognormal(0, 0.28, syllables) / pace
    # The last syllable is drawn out, and phrases breathe in the middle.
    lengths[-1] *= 1.7
    if syllables > 8:
        lengths[syllables // 2] *= 1.45
    edges = np.concatenate([[0], np.cumsum(lengths)])
    n = int((edges[-1] + 0.12) * rate)
    t = np.arange(n) / rate
    ends_up = rng.random() < 0.28
    pitch = np.full(n, 1.12) - 0.3 * t / edges[-1]
    form = np.zeros((4, n))
    loud, hiss = np.zeros(n), np.zeros(n)
    stress = rng.integers(0, 3)
    for i in range(syllables):
        a, b = int(edges[i] * rate), int(edges[i + 1] * rate)
        strong = (i + stress) % 3 == 0 or i == syllables - 1
        v, w = VOWELS[rng.integers(len(VOWELS))], VOWELS[rng.integers(len(VOWELS))]
        glide = np.linspace(0, 0.6 if rng.random() < 0.4 else 0.1, b - a)[None] ** 1.5
        form[:, a:b] = (v[:, None] * (1 - glide) + w[:, None] * glide) * size
        if strong:
            pitch[a:b] += swing * rng.uniform(0.4, 1) * np.sin(np.linspace(0, np.pi, b - a))
        # A consonant: the voice is stopped, or hums on through the nose, or hisses.
        shut, kind = min(int(rng.uniform(0.05, 0.12) * rate), (b - a) // 2), rng.random()
        loud[a:b] = (1.0 if strong else 0.45) * rng.uniform(0.75, 1.15)
        loud[a : a + shut] *= 0.3 if kind < 0.35 else 0.03
        if kind > 0.62:
            hiss[a : a + shut] = rng.uniform(0.3, 1)
    loud[int(edges[-1] * rate) :] = 0
    form[:, int(edges[-1] * rate) :] = form[:, int(edges[-1] * rate) - 1 :][:, :1]
    if ends_up:
        pitch += 0.4 * np.clip((t - edges[-1] + 0.35) / 0.35, 0, 1) ** 1.5
    pitch = base * gaussian_filter1d(pitch, 0.03 * rate) * (1 + 0.012 * gaussian_filter1d(rng.standard_normal(n), 0.012 * rate) * np.sqrt(0.012 * rate * 3.5))
    x = throat(pitch, gaussian_filter1d(form, 0.022 * rate, axis=1), rate) * gaussian_filter1d(loud, 0.011 * rate)
    x /= np.sqrt(np.mean(x[np.abs(x) > 0.05 * np.abs(x).max()] ** 2))
    return np.interp(np.arange(int(n * SR / rate)) * rate / SR, np.arange(n), x) + 0.12 * band(rng.standard_normal(int(n * SR / rate)), [2500, 6000], "band") * np.interp(np.arange(int(n * SR / rate)) * rate / SR, np.arange(n), gaussian_filter1d(hiss, 0.008 * rate))


def shape(x: np.ndarray, target: float, rise: float, fall: float, freq: list[float]) -> np.ndarray:
    """As a television's little loudspeaker gives it back, at `target` dB."""
    x = band(x, freq, "band")
    a, b = int(rise * SR), int(fall * SR)
    x[:a] *= np.linspace(0, 1, a) ** 2
    x[-b:] *= np.linspace(1, 0, b) ** 2
    x *= 10 ** (target / 20) / np.sqrt(np.mean(x[a:-b] ** 2))
    return (np.tanh(x / 0.6) * 0.6)[:, None]


def talk() -> list[tuple[int, np.ndarray]]:
    rng = np.random.default_rng(1994)
    return [(who, shape(say(rng, who, int(k)), -24, 0.01, 0.06, [110, 5500])) for who in range(4) for k in (3, 5, 6, 8, 9, 11, 13, 16)]


def laughs() -> list[np.ndarray]:
    """A studio audience: some fifty people, not quite together, some of whom go on a little longer. The last one ends in clapping."""
    rng = np.random.default_rng(1987)
    out, rate = [], 12000
    for seconds, crowd, clap in ((1.7, 24, 0), (2.3, 40, 0), (2.8, 50, 0), (3.6, 55, 0.3), (4.4, 55, 1)):
        n = int((seconds + 0.9) * rate)
        x, t = np.zeros(n), np.arange(n) / rate
        for _ in range(crowd):
            woman = rng.random() < 0.5
            base, beat = rng.uniform(210, 340) if woman else rng.uniform(120, 200), rng.uniform(4.3, 6.2)
            start, stop = rng.gamma(2, 0.09), seconds * rng.uniform(0.35, 1)
            on = (t > start) & (t < start + stop)
            m = int(on.sum())
            if m < rate // 4:
                continue
            s = np.arange(m) / rate
            ha = np.clip(np.sin(2 * np.pi * beat * s * (1 - 0.06 * s)) + 0.35, 0, None) ** 1.2
            pitch = base * (1.25 - 0.38 * s / stop) * (1 + 0.1 * np.sin(2 * np.pi * beat * s))
            form = np.repeat((VOWELS[rng.choice([0, 7, 1])] * (1.15 if woman else 1))[:, None], m, axis=1)
            x[on] += throat(pitch, form, rate) * ha * np.exp(-1.6 * s / stop) * rng.lognormal(0, 0.45)
            x[on] += 0.25 * rng.standard_normal(m) * ha * np.exp(-1.6 * s / stop)
        x /= np.abs(x).max()
        for _ in range(int(clap * 420)):
            at = int(rng.triangular(0.5, 1.6, seconds + 0.6) * rate)
            m = min(n - at, rate // 60)
            x[at : at + m] += 0.12 * rng.standard_normal(m) * np.exp(-np.arange(m) / (rate * 0.003)) * rng.lognormal(0, 0.4)
        up = np.interp(np.arange(int(n * SR / rate)) * rate / SR, np.arange(n), x)
        out.append(shape(up, -25, 0.03, 0.7, [140, 5000]))
    return out


def stings() -> list[np.ndarray]:
    """What plays while the picture changes to the outside of the building: a bass and an electric piano, a bar or two, our own."""
    rng = np.random.default_rng(1991)
    out = []
    for beat, line, chord in ((0.16, [(0, 41), (2, 41), (3, 44), (5, 46), (6, 48), (8, 53)], [65, 69, 72, 75]), (0.19, [(0, 38), (3, 45), (4, 48), (6, 50), (9, 43)], [62, 66, 69, 72]), (0.3, [(0, 48), (2, 55), (4, 52), (6, 43), (8, 48)], [64, 67, 72, 74])):
        n = int((line[-1][0] * beat + 1.6) * SR)
        x = np.zeros(n)
        for at, m in line:
            a = int(at * beat * SR)
            t = np.arange(n - a) / SR
            f = 440 * 2 ** ((m - 69) / 12)
            x[a:] += np.exp(-t * 4.5) * sum(np.sin(2 * np.pi * f * k * t) * np.exp(-t * k * 2.5) / k for k in range(1, 9)) * (1 - np.exp(-t * 400))
        for hit in (line[2][0], line[-1][0]):
            for m in chord:
                a = int((hit * beat + rng.uniform(0, 0.012)) * SR)
                t = np.arange(n - a) / SR
                f = 440 * 2 ** ((m - 69) / 12)
                x[a:] += 0.3 * np.exp(-t * 2.4) * np.sin(2 * np.pi * f * t + 1.6 * np.exp(-t * 7) * np.sin(2 * np.pi * f * t)) * (1 - np.exp(-t * 300))
        out.append(shape(x, -25, 0.005, 0.5, [90, 5000]))
    return out


def flakes(seconds: float) -> np.ndarray:
    """Dry snow on a hood: small ticks all round the ears, mostly faint, now and then a bigger, softer one. Runs round without a seam."""
    rng = np.random.default_rng(12)
    n = int(seconds * SR)
    x = np.zeros((n, 2))
    for _ in range(int(seconds * 34)):
        big = rng.random() < 0.16
        length = rng.uniform(0.004, 0.009) if big else rng.uniform(0.0012, 0.0035)
        m = int(length * 5 * SR)
        t = np.arange(m) / SR
        f = rng.uniform(900, 2200) if big else np.exp(rng.uniform(np.log(2800), np.log(8500)))
        grain = (1 - np.exp(-t / 0.0003)) * np.exp(-t / length) * (np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * 0.5 + gaussian_filter1d(rng.standard_normal(m), SR / (2 * np.pi * f * 1.4)) * 1.6)
        loud = rng.lognormal(-1.1, 0.6) * (1.1 if big else 1)
        side, at = rng.uniform(-1, 1), int(rng.integers(n))
        # Each ear hears its own side first, and brighter.
        for ear, s in enumerate((-side, side)):
            i = (at + int(12 * (1 - s)) + np.arange(m)) % n
            np.add.at(x[:, ear], i, grain * min(loud, 0.9) * 10 ** ((-6 + 6 * s) / 20))
    return x


def lap(whirr: np.ndarray) -> np.ndarray:
    """Twice round a circle of tin track: an engine and three cars over twelve joints, two of them loose. `whirr` is a real one's motor. 18 seconds, without a seam."""
    rng = np.random.default_rng(7)
    laps, period, joints = 2, 9.0, 12
    n = int(laps * period * SR)
    m = SR // 2
    ramp = np.linspace(0, np.pi / 2, m)[:, None]
    body = whirr[:n].copy()
    body[:m] = whirr[:m] * np.sin(ramp) + whirr[n : n + m] * np.cos(ramp)
    body /= np.sqrt(np.mean(body**2))
    # It labours a little on one side, where the board is not quite level.
    body *= (1 + 0.25 * np.sin(2 * np.pi * np.arange(n) / (period * SR)))[:, None]
    out = 0.07 * body[:, 0]
    speed = joints / period
    trucks = [0, 0.14, 0.42, 0.78, 0.96, 1.32, 1.5, 1.86]
    how = rng.uniform(0.35, 0.7, joints)
    how[[2, 9]] = (1.3, 1.0)
    ring = rng.uniform(0.9, 1.15, joints)
    t = np.arange(int(0.05 * SR)) / SR
    for j in range(joints * laps):
        k = j % joints
        for i, back in enumerate(trucks):
            for axle in (0, 0.055):
                at = int((j + back + axle + rng.normal(0, 0.004)) / speed * SR) % n
                tick = np.exp(-t / 0.004) * np.sin(2 * np.pi * 2350 * ring[k] * t) + 0.6 * np.exp(-t / 0.0025) * np.sin(2 * np.pi * 4300 * ring[k] * t) + 1.1 * np.exp(-t / 0.007) * np.sin(2 * np.pi * 620 * ring[k] * t)
                tick *= 1 - np.exp(-t / 0.0004)
                np.add.at(out, (at + np.arange(len(t))) % n, tick * how[k] * (1.25 if i < 2 else 0.8) * rng.uniform(0.75, 1.1))
    return out[:, None]


def thump() -> np.ndarray:
    """A transformer on a pole, some streets off, letting go: a blow in the ground, a grunt of mains, a short sizzle."""
    rng = np.random.default_rng(3)
    t = np.arange(int(1.6 * SR)) / SR
    blow = np.sin(2 * np.pi * (43 * t + 9 * (1 - np.exp(-t / 0.05)) / 20)) * np.exp(-t / 0.17) * (1 - np.exp(-t / 0.003))
    wood = np.sin(2 * np.pi * 96 * t) * np.exp(-t / 0.07) + 0.5 * np.sin(2 * np.pi * 171 * t) * np.exp(-t / 0.045)
    grunt = sum(np.sin(2 * np.pi * 120 * k * t + k) / k**0.8 for k in range(1, 8)) * np.exp(-(((t - 0.075) / 0.05) ** 2))
    noise = band(rng.standard_normal(len(t)), [150, 1400], "band") * (np.exp(-t / 0.03) + 0.12 * np.exp(-t / 0.3))
    x = 1.0 * blow + 0.55 * wood * (1 - np.exp(-t / 0.002)) + 0.24 * grunt + 1.5 * noise
    x = band(x, 1500, "low", 1)
    x[-SR // 2 :] *= np.cos(np.linspace(0, np.pi / 2, SR // 2)) ** 2
    x[:96] *= np.linspace(0, 1, 96)
    return (0.75 * x / np.abs(x).max())[:, None]


def stop() -> np.ndarray:
    """A lens barrel come to the end of its thread: plastic on plastic, felt in the hand as much as heard."""
    rng = np.random.default_rng(12)
    t = np.arange(int(0.16 * SR)) / SR
    x = sum(a * np.sin(2 * np.pi * f * t + p) * np.exp(-t / d) for f, a, d, p in ((148, 1.0, 0.022, 0), (263, 0.6, 0.016, 1), (610, 0.34, 0.008, 2), (1290, 0.2, 0.005, 0), (2750, 0.1, 0.003, 1)))
    x += 0.35 * band(rng.standard_normal(len(t)), [300, 3000], "band") * np.exp(-t / 0.006)
    x *= (1 - np.exp(-t / 0.0007)) * np.linspace(1, 0, len(t))
    return (0.16 * x / np.abs(x).max())[:, None]


def wire(note: float, stiff: float, partials: list[tuple[float, float]], seconds: float) -> np.ndarray:
    """One string of an upright piano, struck once. partials: how loud each is, dB, and how much of it goes in a second once the first of it has gone; as measured on a Knight (out/v4/sound/partials.py). Struck wire is
    stiff, so its partials lie a little wide. Two of these a hair apart beat as a unison does under a tuner's hands: a recorded one already has beats of its own."""
    t = np.arange(int(seconds * SR)) / SR
    x = np.zeros(len(t))
    for i, (loud, goes) in enumerate(partials):
        n = i + 1
        f = note * n * np.sqrt((1 + stiff * n * n) / (1 + stiff))
        # What the bridge takes at once, and what stays in the wire.
        fades = 0.58 * 10 ** (-(goes + 26 + 6 * i) * t / 20) + 0.42 * 10 ** (-goes * t / 20)
        x += 10 ** (loud / 20) * fades * (1 - np.exp(-t / (0.0011 / n))) * np.sin(2 * np.pi * f * t + 0.4 * i)
    x[-int(0.8 * SR) :] *= np.cos(np.linspace(0, np.pi / 2, int(0.8 * SR))) ** 2
    return x[:, None]


def balls() -> list[np.ndarray]:
    """Glass balls on a tree out of doors, thinner than an eggshell, that have come to touch: once, or once more before they rest. Each pair has its own notes."""
    rng = np.random.default_rng(77)
    out = []
    for pair in range(7):
        x = np.zeros(int(0.42 * SR))
        t = np.arange(len(x)) / SR
        notes = [rng.uniform(1750, 3300) for _ in range(2)]
        for touch, at in enumerate([0.002] if pair % 3 == 0 else [0.002, 0.002 + rng.uniform(0.07, 0.15)]):
            since = np.maximum(t - at, 0)
            hard = 0.42**touch * rng.uniform(0.85, 1.1)
            for note in notes:
                # A shell's notes lie close together; the needles it hangs in put it out at once.
                for ratio, much, fades in ((1, 1, 0.05), (1.38, 0.7, 0.04), (1.83, 0.55, 0.028), (2.41, 0.4, 0.018), (3.2, 0.25, 0.01)):
                    x += hard * much * rng.uniform(0.6, 1) * np.sin(2 * np.pi * note * ratio * since) * np.exp(-since / fades) * np.minimum(since / 0.0004, 1) * (t >= at)
        out.append(shape(x, -34, 0.001, 0.08, [900, 12000]))
    return out


def flakes_on_glass() -> list[np.ndarray]:
    """A flake that comes down on a warm bulb: a tick of the glass, and a hiss as long as a breath on a mirror."""
    rng = np.random.default_rng(78)
    out = []
    for i in range(6):
        n = int(rng.uniform(0.13, 0.26) * SR)
        t = np.arange(n) / SR
        hiss = band(rng.normal(size=n), [2600, 8500], "band") * np.minimum(t / 0.006, 1) * np.exp(-t / rng.uniform(0.03, 0.07)) * (0.5 + 0.5 * np.interp(t, np.arange(0, 0.4, 0.004), rng.random(100)))
        tick = np.sin(2 * np.pi * rng.uniform(3300, 5200) * t) * np.exp(-t / 0.0035)
        out.append(shape(hiss / np.abs(hiss).max() + (1.1 if i % 2 else 0.4) * tick, -38, 0.0008, 0.05, [1200, 12000]))
    return out


def ducts() -> list[np.ndarray]:
    """Sheet metal in the walls as it warms and cools: a side of it lets go with a tick, now and then a whole panel with a soft bang."""
    rng = np.random.default_rng(31)
    out = []
    for i in range(12):
        big = i >= 9
        t = np.arange(int((0.6 if big else 0.3) * SR)) / SR
        base = rng.uniform(95, 140) if big else rng.uniform(420, 900)
        x = np.zeros(len(t))
        for k in range(1, 13):
            # A plate's modes crowd together and never fall into a chord.
            f = base * k ** rng.uniform(0.95, 1.12) * rng.uniform(0.94, 1.06)
            x += rng.uniform(0.3, 1) / k**0.7 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / ((0.09 if big else 0.032) / k**0.45 * rng.uniform(0.7, 1.4)))
        x += 0.5 * band(rng.standard_normal(len(t)), [600, 5000], "band") * np.exp(-t / 0.003)
        x *= 1 - np.exp(-t / (0.0025 if big else 0.0004))
        if not big and rng.random() < 0.4:
            back = int(rng.uniform(0.035, 0.08) * SR)
            x[back:] += 0.45 * x[:-back].copy()
        x[-2400:] *= np.linspace(1, 0, 2400)
        out.append(((0.22 if big else 0.14) * x / np.abs(x).max())[:, None])
    return out


def line() -> np.ndarray:
    """A telephone line that nobody has hung up at the other end: carbon and copper, and very far down in it another room, in which a clock goes a little faster than the one here. 24 seconds, without a seam."""
    rng = np.random.default_rng(46)
    beat, ticks = 0.8, 30
    n = int(beat * ticks * SR)
    f = np.fft.rfftfreq(n, 1 / SR)
    # What the wire lets through: nothing under three hundred hertz, nothing over three thousand, and most where the receiver's little plate rings.
    wire = 1 / np.sqrt(1 + (320 / np.maximum(f, 1)) ** 6) / np.sqrt(1 + (f / 3100) ** 8) * (1 + 0.9 * np.exp(-(((f - 1500) / 600) ** 2)))
    hush = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * wire / np.sqrt(np.maximum(f, 200)), n)
    hush /= np.sqrt(np.mean(hush**2))
    t = np.arange(n) / SR
    # It comes and goes, as every line does; whole turns, so that it closes.
    hush *= 1 + 0.16 * np.sin(2 * np.pi * 2 * t / t[-1]) + 0.1 * np.sin(2 * np.pi * 5 * t / t[-1] + 1)
    room = np.zeros(n)
    s = np.arange(int(0.16 * SR)) / SR
    for i in range(ticks):
        tock = i % 2
        tick = (np.sin(2 * np.pi * (1240 if tock else 1510) * s) + 0.6 * np.sin(2 * np.pi * (2230 if tock else 2580) * s + 1)) * np.exp(-s / 0.006) + 0.5 * rng.standard_normal(len(s)) * np.exp(-s / 0.003)
        # The walls of that room answer: it is larger than this one, and emptier.
        tick += 0.35 * rng.standard_normal(len(s)) * np.exp(-s / 0.045)
        np.add.at(room, (int(i * beat * SR) + np.arange(len(s))) % n, tick * (1 - np.exp(-s / 0.0006)) * rng.uniform(0.85, 1.1))
    room = np.fft.irfft(np.fft.rfft(room) * wire, n)
    crackle = np.zeros(n)
    for _ in range(26):
        a = int(rng.integers(n))
        m = np.arange(60)
        np.add.at(crackle, (a + m) % n, rng.normal(0, 1) * np.exp(-m / 9.0))
    crackle = np.fft.irfft(np.fft.rfft(crackle) * wire, n)
    x = 0.1 * hush + 0.42 * room / np.abs(room).max() + 0.22 * crackle / np.abs(crackle).max()
    return x[:, None]


# Jingle Bells (James Lord Pierpont, 1857) as notes of C major and quarters of its own bars, two of which go into one bar of the party's.
VERSE = [(67, 1), (76, 1), (74, 1), (72, 1), (67, 3), (67, 0.5), (67, 0.5), (67, 1), (76, 1), (74, 1), (72, 1), (69, 4), (69, 1), (77, 1), (76, 1), (74, 1), (71, 4), (79, 1), (79, 1), (77, 1), (74, 1), (76, 4),
         (67, 1), (76, 1), (74, 1), (72, 1), (67, 4), (67, 1), (76, 1), (74, 1), (72, 1), (69, 3), (69, 1), (69, 1), (77, 1), (76, 1), (74, 1), (79, 1), (79, 1), (79, 1), (79, 1), (81, 1), (79, 1), (77, 1), (74, 1), (72, 2), (79, 2)]
CHORUS = [(76, 1), (76, 1), (76, 2), (76, 1), (76, 1), (76, 2), (76, 1), (79, 1), (72, 1.5), (74, 0.5), (76, 4), (77, 1), (77, 1), (77, 1.5), (77, 0.5), (77, 1), (76, 1), (76, 1), (76, 0.5), (76, 0.5), (76, 1), (74, 1), (74, 1), (76, 1), (74, 2), (79, 2),
          (76, 1), (76, 1), (76, 2), (76, 1), (76, 1), (76, 2), (76, 1), (79, 1), (72, 1.5), (74, 0.5), (76, 4), (77, 1), (77, 1), (77, 1.5), (77, 0.5), (77, 1), (76, 1), (76, 1), (76, 0.5), (76, 0.5), (79, 1), (79, 1), (77, 1), (74, 1), (72, 4)]
# Root in semitones over C, and what stands on it, one for each of the tune's bars.
CHORDS = {"C": (0, (0, 4, 7, 11)), "F": (5, (0, 4, 7, 9)), "G": (7, (0, 4, 7, 10)), "D": (2, (0, 4, 7, 10)), "A": (9, (0, 3, 7, 10))}
VERSE_CHORDS, CHORUS_CHORDS = "CCCFFGGCCCCFFGGC", "CCCCFCDGCCCCFCGC"


def party() -> np.ndarray:
    """The record on at a party with nobody at it: a drum machine, a rubber bass, an organ stab and an old tune over them, our own playing. 24 bars at 104, without a seam."""
    rng = np.random.default_rng(1993)
    beat, bars = 60 / 104, 24
    n = int(bars * 4 * beat * SR)
    x = np.zeros(n)

    def put(at: float, sound: np.ndarray) -> None:
        # Every second sixteenth comes late: that is the whole dance.
        whole, part = divmod(at * 4 + 1e-6, 2)
        a = int(((whole * 2 + (part if part < 1 else 1.22 + (part - 1) * 0.78)) / 4) * beat * SR)
        np.add.at(x, (a + np.arange(len(sound))) % n, sound)

    def span(seconds: float) -> np.ndarray:
        return np.arange(int(seconds * SR)) / SR

    def pitch(m: float) -> float:
        return 440 * 2 ** ((m - 69) / 12)

    t = span(0.34)
    kick = np.sin(2 * np.pi * (48 * t + 6.5 * (1 - np.exp(-t / 0.028)))) * np.exp(-t / 0.11) * (1 - np.exp(-t / 0.001))
    t = span(0.24)
    clap = band(rng.standard_normal(len(t)), [700, 3800], "band") * (np.exp(-t / 0.075) + sum(np.exp(-np.abs(t - d) / 0.004) for d in (0.0, 0.011, 0.021))) + 0.5 * np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.05)
    t = span(0.07)
    hat = band(rng.standard_normal(len(t)), 5000, "high") * np.exp(-t / 0.018)
    bells = band(rng.standard_normal(len(span(0.12))), [3800, 8500], "band") * np.exp(-span(0.12) / 0.03)

    def bass(m: float, beats: float) -> np.ndarray:
        s = span(beats * beat * 0.92)
        f, phase = pitch(m), 2 * np.pi * pitch(m) * s
        body = sum(np.sin(k * phase) / k * np.exp(-s * (1.5 + 3.2 * k)) for k in range(1, 8) if k * f < 2500)
        return body * (1 - np.exp(-s / 0.004)) * np.clip((s[-1] - s) / 0.02, 0, 1)

    def organ(m: float, beats: float) -> np.ndarray:
        s = span(beats * beat)
        f = pitch(m)
        body = sum(a * np.sin(2 * np.pi * f * k * s + k) for k, a in ((0.5, 0.35), (1, 1), (1.5, 0.3), (2, 0.55), (3, 0.3), (4, 0.18)))
        return body * (1 + 0.12 * np.sin(2 * np.pi * 6.4 * s)) * (1 - np.exp(-s / 0.006)) * np.clip((s[-1] - s) / 0.03, 0, 1)

    def brass(m: float, beats: float) -> np.ndarray:
        s = span(beats * beat * 0.9)
        f = pitch(m) * (1 - 0.03 * np.exp(-s / 0.02) + 0.004 * np.sin(2 * np.pi * 5.3 * s) * np.clip(s / 0.3, 0, 1))
        turn, soft = 2 * np.pi * np.cumsum(f) / SR, 1 - np.exp(-s / 0.03)
        body = sum(np.sin(k * turn) / k * soft**k * (1 + 0.6 * np.exp(-s / 0.1)) for k in range(1, 9))
        return body * np.clip((s[-1] - s) / 0.04, 0, 1)

    # Four bars of the beat alone, the verse, the chorus, and four bars of getting back.
    chords = "CCAAFFGG" + VERSE_CHORDS + CHORUS_CHORDS + "CCAAFFGG"
    for bar in range(bars):
        last = bar % 8 == 7
        for at in (0, 1.75, 2.5, *((3.75,) if last else ())):
            put(bar * 4 + at, 1.0 * kick)
        for at in (1, 3, *((3.5, 3.75) if last else ())):
            put(bar * 4 + at, 0.34 * clap)
        for i in range(16):
            put(bar * 4 + i / 4, (0.13 if i % 4 == 2 else 0.06) * rng.uniform(0.7, 1.2) * hat)
        for i in range(0, 8, 2):
            put(bar * 4 + i / 2, 0.1 * rng.uniform(0.7, 1.2) * bells)
        for half in (0, 1):
            root, tones = CHORDS[chords[(bar * 2 + half) % len(chords)]]
            low = 36 + 5 + (root if root < 7 else root - 12)
            for at, step, long in ((0, 0, 0.7), (0.75, 0, 0.3), (1.25, 12, 0.25), (1.5, 7, 0.45)):
                put(bar * 4 + half * 2 + at, 0.5 * bass(low + step, long))
            for at, long in ((0.5, 0.22), (1.25, 0.35)):
                for m in tones:
                    put(bar * 4 + half * 2 + at, 0.055 * organ(53 + (root + m) % 12, long))
    at = 16.0
    for m, long in VERSE + CHORUS:
        put(at, 0.12 * brass(m + 5 - 12, long / 2))
        at += long / 2
    # Glasses on the shelf by the loudspeaker, and what a room full of coats leaves of the top.
    x = band(np.concatenate([x, x[:SR]]), 5200, "low", 1)[:n]
    x /= np.sqrt(np.mean(x**2))
    return (np.tanh(x * 0.55) / 0.55 * 0.2)[:, None]
