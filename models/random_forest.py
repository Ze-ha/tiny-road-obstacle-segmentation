"""
I use OpenCV's random forest with the ten pixel features from baselines.py.
I compare training on clear images with training on a mix of weather conditions.
"""
import cv2
import numpy as np

from config import CHECKPOINTS, SEED
from data.weather import seed_for


def features(rgb):
    """Build ten color, contrast, texture, edge and position features per pixel."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[:, :, 0]
    local = cv2.blur(lab, (15, 15))
    dx = cv2.Sobel(light, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(light, cv2.CV_32F, 0, 1)
    variance = cv2.blur(light ** 2, (15, 15)) - local[:, :, 0] ** 2
    contrast = np.sqrt(np.maximum(variance, 0))
    y = np.linspace(0, 1, len(rgb), dtype=np.float32)
    height = np.broadcast_to(y[:, None], light.shape)
    return np.dstack([lab, lab - local, abs(dx), abs(dy), contrast, height])


def sample_pixels(mask, key):
    # Without a cap, road and off-road pixels overwhelm the tiny obstacles.
    """Cap the sample count separately for each class."""
    rng = np.random.default_rng(seed_for(key))
    samples = []
    for label, limit in [(0, 512), (1, 512), (2, 160)]:
        indices = np.flatnonzero(mask == label)
        samples.append(rng.choice(indices, min(limit, len(indices)), replace=False))
    return rng.permutation(np.concatenate(samples))


def train(name):
    from data.dataset import SODDataset

    folder = CHECKPOINTS / "new/random_forest"
    path = folder / f"{name}.xml.gz"
    if path.exists():
        raise FileExistsError(f"Training already saved at {path}")
    dataset = SODDataset("train", width=640)
    samples, labels = [], []
    for i, row in enumerate(dataset.rows):
        rgb, mask = dataset.pair(i)
        ids = sample_pixels(mask, row["image"])
        pixels = features(rgb).reshape(-1, 10)[ids]
        if name == "rf_weather":
            # Keep the same pixels and change the weather for three out of four.
            for j, condition in enumerate(["rain", "fog", "low_light"], start=1):
                view = dataset.image(i, condition)
                pixels[j::4] = features(view).reshape(-1, 10)[ids[j::4]]
        samples.append(pixels)
        labels.append((mask.ravel()[ids] == 2).astype(np.int32))

    cv2.setRNGSeed(SEED)
    forest = cv2.ml.RTrees_create()
    forest.setMaxDepth(14)
    forest.setMinSampleCount(8)
    forest.setActiveVarCount(3)
    forest.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 32, 0))
    if not forest.train(np.concatenate(samples), cv2.ml.ROW_SAMPLE, np.concatenate(labels)):
        raise RuntimeError("Random forest training failed")
    folder.mkdir(parents=True, exist_ok=True)
    forest.save(str(path))


def predictor(name):
    path = CHECKPOINTS / "new/random_forest" / f"{name}.xml.gz"
    if not path.exists():
        path = CHECKPOINTS / "random_forest" / f"{name}.xml.gz"
    if not path.exists():
        raise FileNotFoundError(f"Train {name} first. Missing {path}")
    forest = cv2.ml.RTrees_load(str(path))

    def predict(rgb, split, condition, index):
        """Return the fraction of trees voting for an obstacle at each pixel."""
        small = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
        votes = forest.getVotes(features(small).reshape(-1, 10), 0)
        # OpenCV puts class IDs in the first row, then one row per pixel.
        obstacle = list(votes[0]).index(1)
        score = votes[1:, obstacle].reshape(360, 640).astype(np.float32) / 32
        return cv2.resize(score, (1280, 720), interpolation=cv2.INTER_NEAREST)

    return predict
