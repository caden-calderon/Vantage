"""Two little trains, each from a real one. The park's is tin on tin track: the clatter and the single ticks of a tin toy (freesound 335376), laid out as four short cars go over joints. The signalman's is a model railway that runs round and
round (698992), with ticks where its rails meet; three times over, note for note: on a shelf, on a wooden bridge with nothing under it, on a trestle out of doors. Called from cut.py."""
import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

import cut
import made

SR = made.SR


def band(x: np.ndarray, low: float, high: float, order: int = 2) -> np.ndarray:
    return sosfiltfilt(butter(order, [low, high], "band", fs=SR, output="sos"), x)


def loudness(x: np.ndarray, ms: float) -> np.ndarray:
    n = int(ms / 1000 * SR)
    return np.sqrt(np.convolve(x**2, np.hanning(n) / np.hanning(n).sum(), "same") + 1e-14)


def tin() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Of the tin train that somebody pushes to and fro: the middle of every push, and the single ticks between them."""
    x = band(cut.load("335376")[:, 0], 420, 9500)
    e, slow = loudness(x, 4), loudness(x, 90)
    on = slow > 0.35 * np.quantile(slow, 0.9)
    edges = np.flatnonzero(np.diff(on.astype(int)))
    runs = [(a, b) for a, b in zip(edges, edges[1:]) if on[(a + b) // 2] and b - a > 0.2 * SR]
    cores = [x[a + int(0.04 * SR) : b - int(0.04 * SR)] for a, b in runs]
    cores = [c / np.sqrt(np.mean(c**2)) for c in cores]
    ticks = []
    for a, b in ((p[1], q[0]) for p, q in zip(runs, runs[1:])):
        gap = e[a + int(0.03 * SR) : b - int(0.03 * SR)]
        if len(gap) < 0.12 * SR:
            continue
        k = int(gap.argmax()) + a + int(0.03 * SR)
        one = x[k - int(0.004 * SR) : k + int(0.05 * SR)].copy()
        if np.abs(one).max() > 6 * np.median(gap) and np.abs(one).max() > 0.01:
            one *= np.minimum(1, np.arange(len(one)) / (0.002 * SR)) * np.exp(-np.maximum(0, np.arange(len(one)) / SR - 0.02) / 0.009)
            ticks.append(one / np.abs(one).max())
    return cores, ticks


def rolling(cores: list[np.ndarray], n: int, rng: np.random.Generator) -> np.ndarray:
    """One long roll out of many short ones, that runs into its own beginning."""
    out, step, size = np.zeros(n), int(0.085 * SR), int(0.17 * SR)
    window = np.sin(np.pi * np.arange(size) / size)
    for at in range(0, n - n % step, step):
        c = cores[rng.integers(len(cores))]
        a = rng.integers(max(1, len(c) - size))
        g = c[a : a + size]
        np.add.at(out, (at + np.arange(len(g))) % n, g * window[: len(g)] * rng.uniform(0.75, 1.1))
    return out


def over(out: np.ndarray, at: float, x: np.ndarray, loud: float) -> None:
    np.add.at(out, (int(at * SR) + np.arange(len(x))) % len(out), x * loud)


def park() -> np.ndarray:
    """An engine and three cars on two axles each, 34 cm in a second, over sheet metal rails a hand and a half long: 14 seconds, half its circle. Two joints are loose."""
    rng, (cores, ticks) = np.random.default_rng(11), tin()
    seconds, joints = 14.0, 18
    n = int(seconds * SR)
    t = np.arange(n) / SR
    beat = seconds / joints
    # It clatters harder where a car is just over the joint, and pulls a little unevenly.
    roll = soft(band(rolling(cores, n, rng), 420, 4600), 2800) * (0.75 + 0.2 * np.sin(2 * np.pi * t / seconds) + 0.14 * np.sin(2 * np.pi * 5 * t / seconds + 1))
    out = 0.085 * roll
    axles = [0, 0.16, 0.36, 0.5, 0.7, 0.84, 1.04, 1.18]
    how = rng.uniform(0.4, 0.75, joints)
    how[[4, 13]] = 1.25, 1.0
    voice, where = rng.integers(len(ticks), size=joints), rng.normal(0, 0.035, joints)
    ticks = [soft(x, 3200) for x in ticks]
    for j in range(joints):
        for i, back in enumerate(axles):
            tick = ticks[(voice[j] + (i % 2)) % len(ticks)]
            over(out, (j * beat + where[j] + back * 0.42 + rng.normal(0, 0.006)) % seconds, tick, how[j] * (1.2 if i < 2 else 0.8) * rng.uniform(0.6, 1.1) * 0.62)
    # Tin on boards under snow: a small hollow box.
    return uneven(out + 0.8 * np.roll(band(out, 480, 1100, 1), int(0.0015 * SR)), 0.045, rng)


def uneven(x: np.ndarray, much: float, rng: np.random.Generator) -> np.ndarray:
    """Never quite the same speed, and back at the first one where it comes round."""
    n = len(x)
    t = np.arange(n) / n
    sway = sum(rng.uniform(0.4, 1) / k * np.sin(2 * np.pi * (k * t + rng.uniform())) for k in (1, 2, 3, 5))
    at = np.cumsum(1 + much * (sway - sway.mean()))
    return np.interp(at * n / at[-1] % n, np.arange(n), x)


def soft(x: np.ndarray, top: float) -> np.ndarray:
    return sosfiltfilt(butter(1, top, "low", fs=SR, output="sos"), x)


def answer(modes: list[tuple[float, float, float]], seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = sum(a * np.exp(-t / fades) * np.sin(2 * np.pi * f * t) for f, a, fades in modes)
    return x / np.sqrt(np.sum(x**2))


def signalman() -> dict[str, np.ndarray]:
    """Twice round for the recorded one is once round for us: 28.8 seconds would be too much to keep, so one lap of it, its coming and going taken out."""
    rng, n = np.random.default_rng(5), int(14.4 * SR)
    m = SR
    x = cut.load("698992", 1.0, 16.5)[:, 0]
    x = soft(band(x, 170, 6000), 2600)
    x /= loudness(x, 900)
    ramp = np.linspace(0, np.pi / 2, m)
    run = x[:n].copy()
    run[:m] = x[:m] * np.sin(ramp) + x[n : n + m] * np.cos(ramp)
    # The motor sings under everything, far back: the wheels are what one hears, and they are half the size of the tin ones.
    cores, ticks = tin()
    small = [np.interp(np.arange(int(len(c) / 1.35)) * 1.35, np.arange(len(c)), c) for c in cores]
    t = np.arange(n) / n
    wheels = soft(band(rolling(small, n, rng), 600, 6000), 3000) * (0.8 + 0.16 * np.sin(2 * np.pi * 2 * t) + 0.12 * np.sin(2 * np.pi * 7 * t + 2))
    run = 0.3 * soft(run, 1300) + 0.62 * wheels / np.sqrt(np.mean(wheels**2))
    taps = np.zeros(n)
    # Rails of ninety centimetres, 36 centimetres in a second: every car says it twice at each end.
    axles = [0, 0.05, 0.2, 0.25, 0.46, 0.51, 0.72, 0.77, 0.98, 1.03]
    for j in range(6):
        one = sosfiltfilt(butter(2, 1900, "high", fs=SR, output="sos"), ticks[(3 * j) % len(ticks)])
        for i, back in enumerate(axles):
            over(taps, (j * 2.4 + (0.05, -0.12, 0.09, 0, -0.06, 0.11)[j] + back + rng.normal(0, 0.003)) % 14.4, one, rng.uniform(0.6, 1) * (1.15 if i < 4 else 0.85))
    run, taps = uneven(run, 0.02, rng), soft(taps, 4200)
    dry = 0.18 * run + 0.62 * taps
    low = band(run, 170, 900)

    def on(modes: list[tuple[float, float, float]], wet: float, bottom: float, top: float, less: float) -> np.ndarray:
        # Round and round: what rings on past the end belongs to the beginning.
        source = dry + 0.12 * low
        rung = fftconvolve(np.concatenate([source, source]), answer(modes, 0.5))[n : 2 * n]
        rung *= np.sqrt(np.mean(dry**2) / np.mean(rung**2))
        return band(np.tile(less * dry + wet * rung, 3), bottom, top)[n : 2 * n]

    return {
        "shelf": on([(212, 1, 0.022), (338, 0.8, 0.018), (560, 0.5, 0.012), (905, 0.3, 0.007)], 0.75, 120, 5600, 1),
        "bridge": on([(118, 1, 0.034), (171, 0.9, 0.028), (243, 0.8, 0.022), (352, 0.6, 0.016), (530, 0.4, 0.01)], 1.5, 70, 5200, 0.8),
        "trestle": on([(405, 0.9, 0.013), (640, 1, 0.009), (1010, 0.5, 0.006)], 0.6, 300, 4600, 1.0),
    }
