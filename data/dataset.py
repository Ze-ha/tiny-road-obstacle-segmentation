"""
I load RGB frames, labels and LiDAR from SOD, reusing saved views when available.
Training pairs share a resolution. Evaluation always uses the original mask.
"""
import hashlib
import json
from csv import DictReader
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from config import ALL, LEVELS, PROJECT, SOD, WEATHERS
from data.prepare import records
from data.transforms import resize
from data.weather import depth_fog, training_levels, weather


def labels(raw):
    """0 off-road, 1 road, 2 obstacle, 255 ignored."""
    if np.any((raw > 10) & (raw != 255)):
        raise ValueError("Unexpected SOD class ID")
    mask = raw.copy()
    mask[(raw >= 2) & (raw <= 10)] = 2
    return mask


def cache_files(split, width, rows):
    """Read the old arrays only when their frame order matches this split."""
    data = PROJECT / "data"
    signature = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    paths = {}
    if width == 640 and split == "train":
        folder = data / "full_views"
        index = folder / "index.json"
        if index.exists() and json.loads(index.read_text())["train"] == rows:
            for name in ("original", "labels"):
                paths[name] = folder / f"train_{name}.npy"
            for name in ("rain", "fog", "low_light"):
                paths[name + "_medium"] = folder / f"train_{name}.npy"
        folder = data / "full_training_strength"
        info = folder / "protocol.json"
        if info.exists() and json.loads(info.read_text())["records_sha256"] == signature:
            for name in ("rain", "fog", "low_light"):
                paths[name] = folder / f"train_{name}.npy"

    folder = data / "final_study" / f"{split}_{width}"
    index = folder / "index.json"
    if index.exists() and json.loads(index.read_text()) == rows:
        paths.update({p.stem: p for p in folder.glob("*.npy")})

    if width == 1280:
        folder = data / "research10h_native" / split
        info = folder / "complete.json"
        source = PROJECT / "results/manifest.csv"
        if info.exists() and source.exists():
            with source.open(encoding="utf8", newline="") as file:
                saved_rows = [row for row in DictReader(file) if row["split"] == split]
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if saved_rows == rows and json.loads(info.read_text())["manifest_sha256"] == digest:
                paths["original"] = folder / "rgb.npy"
                paths["labels"] = folder / "mask.npy"
        folder = data / "server25" / split
        info = folder / "complete.json"
        if info.exists() and json.loads(info.read_text())["spec"]["manifest"] == signature:
            paths.update({p.stem: p for p in folder.glob("*.npy")})
    return {name: path for name, path in paths.items() if path.is_file()}


class SODDataset:
    def __init__(self, split, width=1280, use_cache=True):
        self.split = split
        self.width = width
        self.rows = records(split)
        self.levels = {kind: training_levels(kind, len(self)) for kind in WEATHERS}
        self.paths = cache_files(split, width, self.rows) if use_cache else {}
        self.arrays = {}
        self.archive = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.pair(i)

    def _read(self, path, rgb=False):
        if self.archive is None:
            self.archive = ZipFile(SOD)
        with Image.open(BytesIO(self.archive.read(path))) as image:
            return np.array(image.convert("RGB") if rgb else image)

    def _cached(self, name, i):
        """Check the saved array once, then copy just the requested frame."""
        if name not in self.arrays:
            array = np.load(self.paths[name], mmap_mode="r")
            shape = (len(self), self.width * 9 // 16, self.width)
            if name != "labels":
                shape += (3,)
            if array.shape != shape or array.dtype != np.uint8:
                raise ValueError(f"Invalid saved view {self.paths[name]}")
            self.arrays[name] = array
        return self.arrays[name][i].copy()

    def mask(self, i):
        """Always return the native 1280 x 720 mask for evaluation."""
        if self.width == 1280 and "labels" in self.paths:
            return self._cached("labels", i)
        return labels(self._read(self.rows[i]["mask"]))

    def depth(self, i):
        path = self.rows[i]["image"].replace("/image/", "/depth/")
        return self._read(path)

    def image(self, i, condition="original"):
        """Load a saved view or recreate it from the original RGB frame."""
        training_view = self.split == "train" and condition in WEATHERS
        if condition not in ALL and condition != "depth_fog" and not training_view:
            raise ValueError(f"Unknown {self.split} condition {condition}")
        if condition in self.paths:
            return self._cached(condition, i)
        key = self.rows[i]["image"]
        if condition == "original":
            return resize(self._read(key, rgb=True), self.width)
        rgb = self.image(i)
        if condition == "depth_fog":
            return depth_fog(rgb, self.depth(i))
        if training_view:
            kind = condition
            severity = LEVELS[self.levels[kind][i]]
        else:
            kind, severity = condition.rsplit("_", 1)
        return weather(rgb, kind, key, severity)

    def pair(self, i, condition="original"):
        if "labels" in self.paths:
            target = self._cached("labels", i)
        else:
            target = resize(self.mask(i), self.width, mask=True)
        return self.image(i, condition), target
