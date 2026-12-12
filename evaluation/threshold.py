"""I choose one cutoff on validation images, then reuse it for every test condition."""

import numpy as np
from data.prepare import COUNTS

CALIBRATION = {"clear50": ("original", 50), "rain100": ("rain_medium", 100)}


def calibrate(pairs, budget):
    """Keep the highest background scores. Only scores strictly above the cutoff count."""
    valid = 0
    # One more score than the maximum possible number of allowed mistakes.
    keep = COUNTS["val"] * 720 * 1280 * budget // 1_000_000 + 1
    top = np.empty(0, dtype=np.float32)
    floor = -np.inf
    for score, mask in pairs:
        valid += int((mask != 255).sum())
        if score.shape != mask.shape:
            raise ValueError("Scores and ground truth must have the same dimensions.")
        candidates = score[(mask < 2) & (score > floor)]
        top = np.concatenate((top, candidates))
        if len(top) > keep:
            top = np.partition(top, -keep)[-keep:]
            floor = top.min()
    allowed = valid * budget // 1_000_000
    if allowed >= len(top):
        raise ValueError("Check the validation masks and false-positive budget.")
    # Scores tied at the cutoff stay in the background.
    return float(np.partition(top, -allowed - 1)[-allowed - 1])
