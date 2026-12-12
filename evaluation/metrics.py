"""
I count connected obstacles on the original mask and check each one for a hit.
I then pool pixel counts across frames to calculate FP/M and obstacle IoU.
"""

from collections import Counter

import numpy as np
from scipy.ndimage import label

BINS = ("1_31", "32_63", "64_255", "256_1023", "1024plus")


def regions(mask):
    """Group GT pixels labeled 2 whenever they touch by an edge or a corner."""
    ids, count = label(mask == 2, structure=np.ones((3, 3)))
    positions = np.flatnonzero(ids)
    region = ids.ravel()[positions] - 1
    areas = np.bincount(region, minlength=count)
    return positions, region, areas


def measure(prediction, mask, depth=None):
    """Count pixel errors and region hits for one frame at native resolution."""
    if prediction.shape != mask.shape:
        raise ValueError("Evaluate predictions at the original mask size.")
    positions, region, areas = regions(mask)
    found = prediction.ravel()[positions].astype(bool)
    overlap = np.bincount(region[found], minlength=len(areas))
    # Exactly half the obstacle counts as a hit.
    hit = 2 * overlap >= areas

    counts = Counter(frames=1, valid=int((mask != 255).sum()), tp=int(found.sum()),
                     fp=int((prediction & (mask < 2)).sum()), fn=int((~found).sum()))
    bins = np.digitize(areas, [32, 64, 256, 1024])
    for i, name in enumerate(BINS):
        counts[name] = int((bins == i).sum())
        counts["hit_" + name] = int(((bins == i) & hit).sum())

    if depth is not None:
        from evaluation.depth import groups
        for name, detected in zip(groups(depth, positions, region, areas), hit, strict=True):
            counts[name] += 1
            counts["hit_" + name] += int(detected)
    return counts


def summary(counts):
    """Pool counts before dividing. Empty frames still contribute false positives."""
    tiny = sum(counts[b] for b in BINS[:3])
    hits = sum(counts["hit_" + b] for b in BINS[:3])
    union = counts["tp"] + counts["fp"] + counts["fn"]
    return dict(counts, tiny_hits=hits, tiny_total=tiny,
                tiny_recall=hits / tiny if tiny else None,
                fp_million=1e6 * counts["fp"] / counts["valid"] if counts["valid"] else None,
                iou=counts["tp"] / union if union else None)
