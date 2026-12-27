"""Finds sharpness that jumps at a steady interval, which the flicker score adds up and loses.

Some video models redraw one frame in every few and carry its detail to the frames between. The redrawn
frames can come out sharper, so the picture snaps into focus again and again.

    python -m pixelupbench.beat lanczos.mp4 result-a.mp4 result-b.mp4
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import video

INTERVALS = range(2, 25)  # in frames; a clip of 121 frames holds the longest one five times
TREND = INTERVALS[-1] + 1  # slower changes than this belong to the scene


def sharpness(path: Path) -> np.ndarray:
    """Mean difference of a pixel's brightness from its four neighbours, for every frame."""
    found = []
    for frame in video.read(path, brightness=True):
        light = frame.astype(np.int16)
        edges = 4 * light[1:-1, 1:-1] - light[:-2, 1:-1] - light[2:, 1:-1] - light[1:-1, :-2] - light[1:-1, 2:]
        found.append(np.abs(edges).mean())
    return np.array(found)


def beat(result: np.ndarray, resized: np.ndarray) -> dict:
    """The interval that explains most of how sharpness changes, against plain resizing of the same clip.

    ``beat_share`` is how much of the change repeats at that interval: 0 for none, 1 for all of it.
    ``beat_jump`` is how much sharper the sharpest frame of the interval is than its softest.
    """
    ratio = result / np.maximum(resized, 1e-6)
    count = len(ratio)
    found = {"beat_every": None, "beat_share": 0.0, "beat_jump": 0.0}
    if count <= TREND:
        return found
    around = np.convolve(np.pad(ratio, TREND // 2, "reflect"), np.ones(TREND) / TREND, "valid")
    change = ratio / np.maximum(around, 1e-6) - 1
    change -= change.mean()
    total = float((change**2).sum())
    if total < 1e-9:
        return found
    shares, shapes = {}, {}
    for every in INTERVALS:
        if count < 3 * every:
            break
        shapes[every] = np.array([change[at::every].mean() for at in range(every)])
        left = float(((change - shapes[every][np.arange(count) % every]) ** 2).sum())
        # Longer intervals fit chance better, so each is charged for its length.
        shares[every] = 1 - left / (count - every) / (total / (count - 1))
    best = max(shares.values())
    if best <= 0:
        return found
    # A beat every 8 frames also fits 16 and 24, so the shortest that does about as well is the answer.
    every = next(e for e, share in shares.items() if share >= 0.9 * best)
    return {"beat_every": every, "beat_share": round(shares[every], 3), "beat_jump": round(float(np.ptp(shapes[every])), 4)}


def add_missing(scores: dict, videos: Path) -> list[str]:
    """Add the beat to scored rows that lack it, clip by clip. Returns the rows whose video is not the one scored."""
    changed = []
    with ThreadPoolExecutor(4) as pool:
        for name in scores["lanczos"]:
            lacking = {}
            for model, rows in scores.items():
                if name in rows and "beat_share" not in rows[name]:
                    path = videos / model / f"{name}.mp4"
                    if path.exists() and rows[name]["stamp"].partition("-")[2] == video.fingerprint(path):
                        lacking[model] = path
                    else:
                        changed.append(f"{model} {name}")
            if not lacking:
                continue
            plain = pool.submit(sharpness, videos / "lanczos" / f"{name}.mp4")
            sharp = {m: plain if m == "lanczos" else pool.submit(sharpness, path) for m, path in lacking.items()}
            for model, found in sharp.items():
                scores[model][name].update(beat(found.result(), plain.result()))
    return changed


if __name__ == "__main__":
    plain, *results = map(Path, sys.argv[1:])
    base = sharpness(plain)
    for path in results:
        print(path, beat(sharpness(path), base))
