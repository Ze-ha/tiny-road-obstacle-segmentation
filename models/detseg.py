"""
I use the official DetSeg-R detector through detseg_boxes.py to generate boxes.
For the comparison I read the saved boxes and boost RbA scores inside their union.
"""
import json
import math
import sys
from contextlib import chdir

import numpy as np

from config import CHECKPOINTS, MEDIUM, PROJECT, RESULTS

BOXES = RESULTS / "predictions/detseg_boxes"
ARCHIVE = CHECKPOINTS / "detseg/boxes"


def proposals(split, condition):
    path = BOXES / split / f"{condition}.json"
    if not path.exists():
        path = ARCHIVE / split / path.name
    if not path.exists():
        raise FileNotFoundError("Run python -m models.detseg in the DetSeg environment first.")
    data = json.loads(path.read_text(encoding="utf8"))
    expected = {"val": 496, "test": 491}
    if data["master_wh"] != [960, 540] or len(data["rows"]) != expected[split]:
        raise ValueError(f"Incorrect frames or image size in {path}")
    return data["rows"]


def refine(score, boxes):
    """Add one point inside the union of the rescaled boxes."""
    h, w = score.shape
    inside = np.zeros_like(score, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        left, right = [max(0, math.ceil(x * w / 960)) for x in (x0, x1)]
        top, bottom = [max(0, math.ceil(y * h / 540)) for y in (y0, y1)]
        inside[top:bottom, left:right] = True
    # Overlapping boxes should boost a pixel only once.
    return score + inside


def predictor():
    from models.rba import predictor as rba

    predict_rba = rba()
    saved_boxes = {}

    def predict(rgb, split, condition, index):
        # Read each box file once for the whole sequence of frames.
        key = (split, condition)
        if key not in saved_boxes:
            saved_boxes[key] = proposals(split, condition)
        boxes = saved_boxes[key][index]["boxes"]
        return refine(predict_rba(rgb, split, condition, index), boxes)

    return predict


def generate_boxes():
    """Run the official detector in its own environment on the original 960px views."""
    sys.path.append(str(PROJECT))
    with chdir(PROJECT):
        import detseg_boxes

        import torch
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        from mmdet.registry import MODELS

        init_default_scope("mmdet")
        cfg = Config.fromfile(str(detseg_boxes.CONFIG))
        cfg.model.language_model.name = str(CHECKPOINTS / "detseg/bert")
        model = MODELS.build(cfg.model)
        weights = torch.load(CHECKPOINTS / "detseg/detseg.pth", map_location="cpu", weights_only=True)
        missing, _ = model.load_state_dict(weights.get("state_dict", weights), strict=False)
        if set(missing).intersection(dict(model.named_parameters())):
            raise ValueError("Incomplete DetSeg weights")
        model.cuda().eval()
        for split in ("val", "test"):
            folder = BOXES / split
            folder.mkdir(parents=True, exist_ok=True)
            for condition in ("original",) if split == "val" else MEDIUM:
                path = PROJECT / "data/final_study" / f"{split}_960" / f"{condition}.npy"
                images = np.load(path, mmap_mode="r")
                rows = [{"boxes": detseg_boxes.boxes(model, image)} for image in images]
                data = dict(master_wh=[960, 540], rows=rows)
                (folder / f"{condition}.json").write_text(json.dumps(data), encoding="utf8")


if __name__ == "__main__":
    generate_boxes()
