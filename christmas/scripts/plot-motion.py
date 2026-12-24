"""Plots what scripts/motion.mjs wrote and checks it against the comfort rules. usage: plot-motion.py IN.json OUT.png (numpy, scipy, matplotlib)"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

moves = json.loads(Path(sys.argv[1]).read_text())
fig, axes = plt.subplots(6, len(moves), figsize=(4 * len(moves), 15), squeeze=False)
for c, (name, rows) in enumerate(moves.items()):
    d = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    t, feet = d["t"], np.flatnonzero(d["landed"])
    lines = [("head height, cm", [d["up"] * 100]), ("head right / ahead, cm", [d["right"] * 100, d["ahead"] * 100]), ("gaze error at 20 m, deg (x, y)", [d["gazeX"], d["gazeY"]]), ("roll, deg", [d["roll"]]), ("speed, m/s", [d["speed"]])]
    for a, (title, ys) in zip(axes[:, c], lines, strict=False):
        for y in ys:
            a.plot(t, y, lw=1.2)
        a.set_title(f"{name}: {title}", fontsize=9)
        a.vlines(t[feet], *a.get_ylim(), color="0.8", lw=0.7, zorder=0)
    f, p = welch(d["up"] * 100, 60, nperseg=256)
    for k, y in (("height cm", d["up"] * 100), ("gaze y deg", d["gazeY"]), ("roll deg", d["roll"])):
        f, p = welch(y, 60, nperseg=256)
        axes[5, c].semilogy(f, np.sqrt(p * 2 * (f[1] - f[0])), label=k)
    axes[5, c].set_xlim(0, 8), axes[5, c].set_ylim(1e-5, 5), axes[5, c].axvline(3, color="r", lw=0.6), axes[5, c].legend(fontsize=7)
    # How far, in frames, each landing is from the lowest the head gets around it.
    off = [int(np.argmin(d["up"][max(0, i - 9) : i + 10]) - min(9, i)) for i in feet if i + 10 < len(t)]
    fast = np.abs(np.fft.rfft(d["gazeY"] - d["gazeY"].mean())) * 2 / len(t)
    hz = np.fft.rfftfreq(len(t), 1 / 60)
    print(f"{name:6} v {d['speed'].max():.2f} steps {len(feet):2d} height p-p {np.ptp(d['up']) * 100:.1f} cm, gaze err rms {d['gazeX'].std():.3f}/{d['gazeY'].std():.3f} max {np.abs(d['gazeY'] - np.median(d['gazeY'])).max():.2f}, roll max {np.abs(d['roll']).max():.2f}, gaze >3 Hz {fast[hz > 3.2].max():.4f} deg, landing vs low {off}")
plt.tight_layout()
plt.savefig(sys.argv[2], dpi=45)
