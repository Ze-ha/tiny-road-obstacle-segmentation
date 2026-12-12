"""
I turn each model's scores into a native-size mask and count hits on the original GT.
For the 32-epoch runs I average the global and crop logits before thresholding.
"""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from config import ARCHIVE, CHECKPOINTS, RESULTS
from data.dataset import SODDataset
from evaluation.metrics import measure, summary
from evaluation.threshold import CALIBRATION, calibrate


def b0_scores(model, images, width, mode="single"):
    """Subtract the stronger background logit from the obstacle logit."""
    import torch
    import torch.nn.functional as F
    from models.segformer import normalize

    def resize(logits, size):
        return F.interpolate(logits, size, mode="bilinear", align_corners=False)

    def full(w):
        small = F.interpolate(x, size=(w * 9 // 16, w), mode="area")
        return model(small).logits

    with torch.inference_mode():
        batch = torch.from_numpy(np.stack(images)).to(model.device)
        x = normalize(batch.permute(0, 3, 1, 2).float() / 255)
        if mode == "single":
            logits = full(width)
        elif mode == "dual":
            logits = (resize(full(640), (720, 1280)) + resize(full(960), (720, 1280))) / 2
        elif mode == "tile":
            if x.shape[-2:] != (540, 960) or width != 640:
                raise ValueError("The tiled run uses 640-wide crops of the 960-wide view.")
            logits = resize(full(640), (540, 960))
            count = torch.ones_like(logits[:, :1])
            for y in (0, 180):
                for left in (0, 320):
                    patch = x[:, :, y:y+360, left:left+640]
                    logits[:, :, y:y+360, left:left+640] += resize(model(patch).logits, (360, 640))
                    count[:, :, y:y+360, left:left+640] += 1
            # Some pixels appear in more crops than others.
            logits /= count
        else:
            raise ValueError(mode)
        logits = resize(logits, (720, 1280))
        # Compare the obstacle with the stronger background class.
        score = logits[:, 2] - torch.maximum(logits[:, 0], logits[:, 1])
        return score.cpu().numpy()


def run(name, stream, rule, conditions, source, native, compare_rules=False):
    """Choose one validation cutoff and reuse it across the requested views."""
    view_width = 1280 if native else 960
    if rule in CALIBRATION:
        view, budget = CALIBRATION[rule]
        validation = SODDataset("val", width=view_width)
        cutoff = calibrate(stream(validation, view), budget)
    else:
        cutoff = {"argmax": 0.0, "majority": 0.5}[rule]

    split = "val" if rule == "argmax" else "test"
    rules = {rule: cutoff}
    if compare_rules:
        rules["argmax"] = 0.0  # Slide 14 compares two masks from exactly the same scores.
    folder = RESULTS / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    dataset = SODDataset(split, width=view_width)
    for condition in conditions:
        totals = {key: Counter() for key in rules}
        use_depth = split == "test" and condition == "original"
        for i, (score, mask) in enumerate(stream(dataset, condition)):
            lidar = dataset.depth(i) if use_depth else None
            for key, cut in rules.items():
                totals[key].update(measure(score > cut, mask, lidar))
        for key, counts in totals.items():
            if counts["frames"] != len(dataset):
                raise ValueError("Missing frames in evaluation")
            row = dict(model=name, source=str(source), split=split, condition=condition,
                       rule=key, threshold=rules[key])
            row.update(summary(counts))
            path = folder / f"{split}_{condition}_{key}.csv"
            with path.open("w", newline="", encoding="utf8") as file:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow(row)
            rows.append(row)
            print(name, condition, key, row["tiny_hits"], "hits,", round(row["fp_million"], 2), "FP/M")
    return rows


def evaluate(name, *, width=640, mode="single", rule="clear50", conditions=("original",),
             native=False, checkpoint=None, depth=False):
    import torch
    from models.segformer import load

    path = CHECKPOINTS / "new" / name
    if checkpoint is not None:
        path = Path(checkpoint)
    elif not (path / "model.safetensors").is_file():
        path = ARCHIVE[name]
    model = load(path, "cuda" if torch.cuda.is_available() else "cpu").eval()

    def stream(dataset, condition):
        # The resolution study resizes uint8 RGB directly from 1280. Earlier runs
        # start from the 960 weather views and resize normalized tensors instead.
        batch = 1 if mode == "tile" else 4
        for start in range(0, len(dataset), batch):
            ids = range(start, min(start + batch, len(dataset)))
            images = [dataset.image(i, condition) for i in ids]
            if native and width != 1280:
                import cv2
                images = [cv2.resize(im, (width, width * 9 // 16), interpolation=cv2.INTER_AREA)
                          for im in images]
            for i, score in zip(ids, b0_scores(model, images, width, mode), strict=True):
                # Keep only one batch of full-size scores in memory.
                yield score, dataset.mask(i)

    return run(f"{name}_{mode}{width}", stream, rule, conditions, path, native, depth)


def benchmark(name, predict, *, rule="clear50", conditions=("original",), native=False):
    """Use the same metrics for the forest and anomaly models."""
    def stream(dataset, condition):
        for i in range(len(dataset)):
            rgb = dataset.image(i, condition)
            yield predict(rgb, dataset.split, condition, i), dataset.mask(i)

    return run(name, stream, rule, conditions, name, native)
