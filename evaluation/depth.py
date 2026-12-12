"""I use the depth ranking within each frame because the LiDAR values have no confirmed unit."""

import numpy as np


def groups(depth, positions, region, areas):
    """Assign each region to a depth third or mark it unknown."""
    labels = []
    visible = np.sort(depth[depth > 0])
    values = depth.ravel()[positions]
    for i in range(len(areas)):
        samples = values[(region == i) & (values > 0)]
        if not len(samples):
            labels.append("unknown")
            continue
        # Compare the median with all valid depths in this frame.
        rank = np.searchsorted(visible, np.median(samples)) / len(visible)
        if rank < 1 / 3:
            labels.append("near")
        elif rank < 2 / 3:
            labels.append("middle")
        else:
            labels.append("far")
    return labels
