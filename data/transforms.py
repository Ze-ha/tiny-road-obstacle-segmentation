"""
I move the image and mask together. Nearest-neighbor sampling keeps the class
IDs intact, and 255 tells the loss to skip empty corners after a rotation.
"""
import numpy as np


def resize(array, width, mask=False):
    if array.shape[1] == width:
        return array
    import cv2

    height = round(array.shape[0] * width / array.shape[1])
    method = cv2.INTER_NEAREST if mask else cv2.INTER_AREA
    return cv2.resize(array, (width, height), interpolation=method)


def rotate(rgb, mask, angle):
    """Apply the same rotation to RGB and labels, ignoring new mask corners."""
    import cv2

    h, w = mask.shape
    center = ((w - 1) / 2, (h - 1) / 2)
    # Use the same center and angle for the image and mask.
    matrix = cv2.getRotationMatrix2D(center, angle, 1)
    image = cv2.warpAffine(rgb, matrix, (w, h), flags=cv2.INTER_LINEAR)
    labels = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=255)
    return image, labels


def scale(rgb, mask, rng):
    """Crop or pad the scaled pair back to its original size."""
    import cv2

    h, w = mask.shape
    factor = rng.uniform(0.5, 2.0)
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    x = rng.integers(abs(size[0] - w) + 1)
    y = rng.integers(abs(size[1] - h) + 1)
    image = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
    labels = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)

    if factor >= 1:
        return image[y:y+h, x:x+w].copy(), labels[y:y+h, x:x+w].copy()
    padded = np.zeros_like(rgb)
    target = np.full_like(mask, 255)
    padded[y:y+size[1], x:x+size[0]] = image
    target[y:y+size[1], x:x+size[0]] = labels
    return padded, target


def transform(rgb, mask, geometry, seed, epoch, index):
    rng = np.random.default_rng([seed, epoch, index, 913])
    if geometry == "scale":
        return scale(rgb, mask, rng)
    if geometry == "rotate" and rng.random() < 0.5:
        return rotate(rgb, mask, rng.uniform(-7, 7))
    if geometry not in ("native", "rotate"):
        raise ValueError(f"Unknown transform {geometry}")
    return rgb.copy(), mask.copy()


def rotate_batch(x, gt, rng, limit=7):
    """SegFormer applies the roll after RGB normalization, on the training device."""
    import torch
    import torch.nn.functional as F

    n, _, h, w = x.shape
    angle = np.deg2rad(rng.uniform(-limit, limit, n)) * (rng.random(n) < 0.5)
    rng.random(n)  # The original loop sampled a flip even when flips were disabled.

    # Grid coordinates span [-1, 1] on each axis, so correct for the aspect ratio.
    matrix = np.zeros((n, 2, 3), np.float32)
    matrix[:, 0, 0] = matrix[:, 1, 1] = np.cos(angle)
    matrix[:, 0, 1] = -np.sin(angle) * h / w
    matrix[:, 1, 0] = np.sin(angle) * w / h
    grid = F.affine_grid(torch.from_numpy(matrix).to(x.device), x.shape, align_corners=False)
    image = F.grid_sample(x, grid, align_corners=False)

    # Shift class IDs so padding zeros cannot be confused with off-road pixels.
    shifted = (gt.float() + 1)[:, None]
    labels = F.grid_sample(shifted, grid, mode="nearest", align_corners=False)[:, 0].long() - 1
    return image, labels.masked_fill(labels < 0, 255)
