# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Would anyone hear it? Sets sounds rendered alone against the hush of the snow, in bands as wide as the ear's, and looks for clicks.

usage: [AGAINST=hush] uv run tools/audio/heard.py DIR [SCENARIO ...]    after scripts/listen.mjs DIR hush SCENARIO ...
A tone is just heard at about -4 dB against the noise in its band. A click is a jump at the very top of the spectrum, far over its surroundings.
"""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, stft

FOLDER = Path(sys.argv[1])
CENTRES = np.array([60, 120, 180, 240, 350, 450, 570, 700, 840, 1000, 1170, 1370, 1600, 1850, 2150, 2500, 2900, 3400, 4000, 4800, 5800, 7000, 8500])
EDGES = np.concatenate([[30], np.sqrt(CENTRES[1:] * CENTRES[:-1]), [10000]])


def load(name: str) -> np.ndarray:
    return wavfile.read(FOLDER / f"{name}.wav")[1].astype(np.float64) / 32768


def bands(x: np.ndarray) -> np.ndarray:
    """dB in each band of the ear, every 50 ms, the louder ear."""
    out = []
    for ear in x.T:
        f, _, z = stft(ear, 48000, nperseg=9600, noverlap=7200, boundary=None)
        p = np.abs(z) ** 2
        out.append(np.stack([p[(f >= a) & (f < b)].sum(axis=0) for a, b in itertools.pairwise(EDGES)]))
    return 10 * np.log10(np.maximum(*out) + 1e-14)


def clicks(x: np.ndarray) -> str:
    y = np.abs(sosfiltfilt(butter(6, 15000, "high", fs=48000, output="sos"), x.mean(axis=1)))
    y = 20 * np.log10(y[: len(y) // 48 * 48].reshape(-1, 48).max(axis=1) + 1e-7)
    over = y - median_filter(y, 101)
    found = [i for i in np.argsort(-over)[:4] if over[i] > 20 and y[i] > -95]
    return " ".join(f"{i / 1000:.2f}s {y[i]:.0f}dB(+{over[i]:.0f})" for i in found) or "none"


AGAINST = os.environ.get("AGAINST", "hush")
hush = np.median(bands(load(AGAINST)), axis=1)
for name in sys.argv[2:]:
    x = load(name)
    s = bands(x) - hush[:, None]
    best = s.max(axis=0)
    band = int(np.argmax(np.percentile(s, 95, axis=1)))
    q = np.percentile(best, [5, 50, 95, 100])
    print(f"{name:12} against {AGAINST}: {q[0]:4.0f} /{q[1]:4.0f} /{q[2]:4.0f} /{q[3]:4.0f} dB (5, 50, 95 %, most), most at {CENTRES[band]} Hz, heard {100 * np.mean(best > -4):3.0f} % of the time; clicks {clicks(x)}")
