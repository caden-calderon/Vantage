# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pillow"]
# ///
"""Lays the ground's and the air's light out as pictures, to look at. usage: uv run tools/light/maps.py      writes out/light/look/map_*.png"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world import LIGHT, NIGHT, SKY  # noqa: E402

AMBER = np.array([1.0, 0.26, 0.0])


def eye(x: np.ndarray, gain: float = 6.0) -> np.ndarray:
    """Radiance to a picture: a plain shoulder on the brightest channel, which keeps hues."""
    x = np.maximum(x * gain, 0)
    top = np.maximum(x.max(-1, keepdims=True), 1e-9)
    x = x * (1 - np.exp(-top)) / top
    return (np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255).astype(np.uint8)


def main() -> None:
    g, a = np.load(LIGHT / "ground.npz"), np.load(LIGHT / "air.npz")
    out = LIGHT / "look"
    out.mkdir(exist_ok=True)
    e = g["ground"].astype(np.float32)
    lit = lambda v: v[..., :3] * NIGHT + v[..., -1:] * AMBER * NIGHT  # noqa: E731
    Image.fromarray(eye(0.8 * (lit(e) + e[..., 3:4] * SKY * NIGHT))[::2, ::2]).save(out / "map_ground.png")
    Image.fromarray((np.clip(e[..., 3], 0, 1) * 255).astype(np.uint8)[::2, ::2]).save(out / "map_sky.png")
    t = g["toward"].astype(np.float32)
    Image.fromarray((np.clip(np.concatenate([t[..., :3] * 0.5 + 0.5, t[..., 4:7] * 0.5 + 0.5], 0), 0, 1) * 255).astype(np.uint8)[::2, ::2]).save(out / "map_toward.png")
    rng = np.random.default_rng(3)
    tone = rng.integers(40, 255, (20, 3))
    tone[0] = 0
    s = np.concatenate([g["shares"], g["shares_all"]], 0)
    mix = s[..., 2:3] / 255
    Image.fromarray((tone[s[..., 0]] * mix + tone[s[..., 1]] * (1 - mix)).astype(np.uint8)).resize((512, 896), 0).save(out / "map_shares.png")
    c = g["cover"].astype(np.float32)
    Image.fromarray((np.where(np.isfinite(c), np.clip(c / 12, 0, 1), 0) * 255).astype(np.uint8)).save(out / "map_cover.png")
    air = a["air"].astype(np.float32)
    flat = np.concatenate([lit(air[k]) for k in (3, 7, 14)], 1)
    upright = np.concatenate([lit(air[::-1, z]).repeat(2, 0) for z in range(60, 200, 14)], 0)
    Image.fromarray(eye(flat, 20)).save(out / "map_air.png")
    Image.fromarray(eye(upright, 20)).resize((1024, upright.shape[0] * 4), 0).save(out / "map_air_upright.png")
    print("wrote", out)


if __name__ == "__main__":
    main()
