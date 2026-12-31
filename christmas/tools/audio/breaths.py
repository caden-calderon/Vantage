"""The visitor's breath: one man nearly throughout (freesound 371173), by the nose, by the mouth and worn out; others where he never ran. Halves are cut where the envelope is lowest. Called from cut.py."""
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, istft, sosfiltfilt, stft

import cut

# By the nose, resting; in and out in turn.
NOSE = [(3.55, 4.65), (5.0, 6.65), (7.7, 9.25), (9.5, 11.1), (22.85, 24.45), (24.6, 27.8), (15.5, 17.6), (105.6, 107.1), (107.15, 109.7), (109.8, 111.3), (111.55, 113.5), (113.95, 115.0), (115.05, 116.95)]
NOSE_IN = {3.55, 7.7, 22.85, 105.6, 109.8, 113.95}
# By the nose with something to do: another man, quicker.
QUICK = [(2.55, 2.99), (2.95, 3.58), (5.89, 6.28), (6.9, 7.62), (8.48, 8.81), (8.77, 9.36), (10.26, 10.61), (10.57, 11.16), (11.14, 11.48), (11.44, 12.01)]
# By the mouth: walking it off.
MOUTH = [(40.05, 41.68), (41.68, 45.1), (45.45, 47.52), (47.52, 50.2), (52.05, 53.9), (53.9, 56.95), (57.65, 59.95)]
# And after a long run, from deep down. The fifth holds his breath in between: both are drawn in.
SPENT = [(74.0, 76.18), (76.18, 79.7), (81.3, 83.26), (83.26, 86.2), (86.25, 88.2), (90.45, 92.17), (92.17, 96.5), (96.5, 99.2)]
SPENT_IN = {74.0, 81.3, 86.25, 90.45}
# Running, each half less than a second: the first one of all.
RUNS = [(0.2, 1.06), (1.22, 2.24), (2.58, 3.55), (3.6, 4.55), (4.9, 5.8), (5.95, 6.82), (7.2, 8.1), (8.36, 9.35), (9.52, 10.46), (10.68, 11.5)]
# Another who jogs, a little lighter than he is: made a tenth lower. This one begins by letting go.
JOGS = [(0.08, 0.95), (0.93, 2.07), (2.38, 3.6), (3.81, 4.79), (5.36, 6.36), (6.36, 7.36)]
JOGS_IN = {0.93, 3.81, 6.36}

Span = tuple[float, float]
Sound = tuple[dict, np.ndarray]


def leveled(x: np.ndarray, target: float = -26) -> np.ndarray:
    return x * 10 ** ((target - cut.presence(x)) / 20)


def unwhistled(x: np.ndarray) -> np.ndarray:
    """Air in a narrow place sings, softly, near 2.7 and 4.8 kHz: whatever line stands out of the rushing round it is put back into it."""
    f, _, z = stft(x[:, 0], cut.SR, nperseg=2048, noverlap=1536)
    e = uniform_filter1d(np.abs(z) ** 2, 7, axis=1) + 1e-14
    over = e / median_filter(e, (31, 1))
    gain = np.where((f > 550)[:, None], np.minimum(1, (10**0.45 / over) ** 0.5), 1)
    y = istft(z * gain, cut.SR, nperseg=2048, noverlap=1536)[1][: len(x)]
    return y[:, None]


def taken(name: str, spans: list[Span], high: float, rise: float, fall: float) -> list[np.ndarray]:
    return [leveled(cut.fade(unwhistled(x), rise, fall)) for x in cut.pieces(name, spans, high, 0.005, 0.005, -26)]


def halves(what: str, name: str, spans: list[Span], high: float, rise: float, fall: float, drawn: set[float] | None = None) -> list[Sound]:
    """`drawn`: which of them go in, by where they begin; every other one without it."""
    return [({"what": what, "in": a[0] in drawn if drawn else i % 2 == 0}, x) for i, (a, x) in enumerate(zip(spans, taken(name, spans, high, rise, fall)))]


def lower(x: np.ndarray, by: float) -> np.ndarray:
    n = np.arange(int(len(x) * by)) / by
    return np.interp(n, np.arange(len(x)), x[:, 0])[:, None]


def trembles(x: np.ndarray, seed: int) -> np.ndarray:
    """Cold gets into it: the chest shakes six or seven times a second, never evenly, and less towards the end."""
    rng, n = np.random.default_rng(seed), len(x)
    t = np.arange(n) / cut.SR
    pace = 6.6 + 1.1 * np.interp(t, np.linspace(0, t[-1], 9), rng.uniform(-1, 1, 9))
    deep = 0.78 * np.interp(t, [0, 0.12, 0.6 * t[-1], t[-1]], [0.3, 1, 0.8, 0.35]) * np.interp(t, np.linspace(0, t[-1], 14), rng.uniform(0.7, 1, 14))
    shake = 0.5 + 0.5 * np.cos(2 * np.pi * np.cumsum(pace) / cut.SR + 2.6)
    return x * (1 - deep * shake**1.4)[:, None]


def cupped(x: np.ndarray) -> np.ndarray:
    """Into two hands: what comes back out of them is a small hollow."""
    hollow = sosfiltfilt(butter(1, [330, 900], "band", fs=cut.SR, output="sos"), x, axis=0)
    return cut.passband(0.7 * x + 0.6 * hollow, 4200, "low")


def row() -> list[Sound]:
    out = halves("nose", "371173", NOSE, 230, 0.1, 0.25, NOSE_IN) + halves("quick", "538870", QUICK, 300, 0.05, 0.12) + halves("mouth", "371173", MOUTH, 190, 0.08, 0.3)
    out += halves("spent", "371173", SPENT, 190, 0.08, 0.3, SPENT_IN) + halves("run", "512741", RUNS, 190, 0.05, 0.14)
    out += [(what, lower(x, 1.1)) for what, x in halves("run", "427365", JOGS, 210, 0.05, 0.14, JOGS_IN)]
    out += [({"what": "sniff"}, x) for x in taken("371173", [(66.74, 67.2)], 350, 0.01, 0.08) + taken("412854", [(0.35, 1.2)], 350, 0.02, 0.15) + taken("445975", [(0.02, 0.45), (0.02, 0.92)], 350, 0.01, 0.1)]
    out += [({"what": "cough"}, x) for x in cut.pieces("701403", [(0.02, 0.98)], 130, 0.01, 0.12, -26) + cut.pieces("125418", [(0.42, 1.46), (1.4, 2.27), (2.49, 3.68)], 130, 0.02, 0.14, -26)]
    long = taken("371173", [(41.68, 45.1), (53.9, 56.95), (107.15, 109.7)], 190, 0.08, 0.3)
    out += [({"what": "shiver"}, leveled(trembles(x, s))) for s, x in enumerate(long)]
    gap = np.zeros((int(0.42 * cut.SR), 1))
    huffs = [leveled(cupped(cut.fade(x[: int(n * cut.SR)].copy(), 0.07, 0.3))) for x, n in zip(long, (1.0, 1.15, 0.9))]
    out += [({"what": "hands"}, np.concatenate([huffs[a], gap, 0.8 * huffs[b]])) for a, b in ((0, 1), (2, 0), (1, 2))]
    # Caught in the middle: only the beginning of one drawn in, and shut off.
    return out + [({"what": "catch", "in": True}, x) for x in taken("427365", [(0.93, 1.5), (3.81, 4.3)], 190, 0.03, 0.07)]
