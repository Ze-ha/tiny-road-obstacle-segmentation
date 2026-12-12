"""
I change visibility while keeping the obstacle and its mask in place.
I use the image path as a seed so every model sees the same rain, fog or snow.
"""
import hashlib
import os

import numpy as np

from config import ALL, LEVELS, MEDIUM, SEED, WEATHERS
from data.prepare import COUNTS

TRAIN_VIEWS = ("original", "rain", "fog", "low_light")

# Rain type, streak length, width, blur and brightness.
RAIN = {
    "light": ("drizzle", 8, 1, 1, 0.90),
    "medium": ("default", 14, 1, 3, 0.78),
    "strong": ("heavy", 22, 2, 5, 0.65),
}
FOG = {
    "light": ((0.15, 0.25), 0.08),
    "medium": ((0.40, 0.55), 0.12),
    "strong": ((0.65, 0.80), 0.16),
}
LOW_LIGHT = {
    "light": ((115, 130), (-0.15, -0.08)),
    "medium": ((150, 175), (-0.35, -0.25)),
    "strong": ((195, 220), (-0.50, -0.40)),
}
SNOW = {"light": (0.08, 0.15), "medium": (0.25, 0.35), "strong": (0.50, 0.65)}


def seed_for(key):
    digest = hashlib.sha256(f"{SEED}/{key}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def weather(rgb, kind, key, severity="medium"):
    if kind == "original":
        return rgb
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    import albumentations as A

    if kind == "rain":
        style, length, width, blur, brightness = RAIN[severity]
        steps = [A.RandomRain(rain_type=style, slant_range=(-10, -5), drop_length=length,
                              drop_width=width, blur_value=blur, brightness_coefficient=brightness, p=1)]
    elif kind == "fog":
        density, alpha = FOG[severity]
        steps = [A.RandomFog(fog_coef_range=density, alpha_coef=alpha, p=1)]
    elif kind == "snow":
        steps = [A.RandomSnow(method="texture", snow_point_range=SNOW[severity],
                              brightness_coeff=1.2, p=1)]
    elif kind == "low_light":
        gamma, contrast = LOW_LIGHT[severity]
        steps = [
            A.RandomGamma(gamma_limit=gamma, p=1),
            A.RandomBrightnessContrast(brightness_limit=(0, 0), contrast_limit=contrast, p=1),
        ]
    else:
        raise ValueError(f"Unknown weather {kind}")
    apply = A.Compose(steps, seed=seed_for(f"{key}/{kind}"), strict=True)
    return apply(image=rgb)["image"]


def depth_fog(rgb, depth):
    """Use relative LiDAR depth to fade distant pixels more strongly."""
    import cv2
    from scipy.ndimage import distance_transform_edt

    # Average only valid returns, then fill empty cells from the nearest observation.
    coverage = cv2.resize((depth > 0).astype("float32"), (160, 90), interpolation=cv2.INTER_AREA)
    if not coverage.any():
        raise ValueError("No LiDAR returns in this frame")
    sums = cv2.resize(depth.astype("float32"), (160, 90), interpolation=cv2.INTER_AREA)
    coarse = sums / np.maximum(coverage, 1e-8)
    nearest = distance_transform_edt(coverage == 0, return_distances=False, return_indices=True)
    dense = cv2.resize(coarse[tuple(nearest)], (rgb.shape[1], rgb.shape[0]))
    far = max(1.0, np.percentile(coarse[coverage > 0], 95))
    transmission = np.exp(-1.8 * np.clip(dense / far, 0, 1.5))[..., None]
    return np.rint(rgb * transmission + 235 * (1 - transmission)).astype("uint8")


def training_levels(kind, n):
    """Assign one fixed strength per frame and weather, balanced across training."""
    rng = np.random.default_rng(seed_for(f"full_training_strength/{kind}"))
    return rng.permutation(np.arange(n) % len(LEVELS))


def schedule(n, epochs, seed=SEED, archive=False):
    """One of each TRAIN_VIEWS per frame every four epochs. FP32 runs used the older order."""
    rng = np.random.default_rng(seed + 1)
    phase = rng.permutation(np.arange(n) % 4)
    if not archive:
        offset = rng.permutation(np.arange(n) % 3)
    plan = np.empty((epochs, n), dtype=np.int8)
    for start in range(0, epochs, 4):
        for step, shift in enumerate(rng.permutation(4)[:epochs - start]):
            view = (phase + shift) % 4
            if not archive:
                mixed = 1 + (view - 1 + offset + start // 4) % 3
                view = np.where(view == 0, 0, mixed)
            plan[start + step] = view
    return plan


def weather_plan(seed, epoch):
    if epoch < 1:
        raise ValueError("Epochs start at 1")
    rng = np.random.default_rng(seed + 1)
    phase = rng.permutation(np.arange(COUNTS["train"]) % 4)
    block, step = divmod(epoch - 1, 4)
    shifts = np.random.default_rng([seed, block, 172]).permutation(4)
    return (phase + shifts[step]) % 4
