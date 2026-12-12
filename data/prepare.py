"""
I keep whole drives together so neighboring frames can't leak into another split.
Only frames with a ground truth mask count toward the 2,919 images on slide 8.
"""
import csv
from collections import Counter, defaultdict
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np

from config import MANIFEST, SOD

COUNTS = {"train": 1932, "val": 496, "test": 491}


def index_archive():
    """Match labeled frames to RGB and depth files in the SOD archive."""
    groups = defaultdict(list)
    with ZipFile(SOD) as archive:
        names = set(archive.namelist())
    for mask in sorted(names):
        path = PurePosixPath(mask)
        if path.parent.name != "labels" or path.suffix != ".png":
            continue
        _, split, sequence, _, filename = path.parts
        image = mask.replace("/labels/", "/image/")
        depth = mask.replace("/labels/", "/depth/")
        if image not in names or depth not in names:
            raise ValueError(f"Missing image or depth for {mask}")
        groups[split, sequence].append((path.stem, image, mask))

    rows = []
    for (split, sequence), frames in sorted(groups.items()):
        # Keep the early pilot flag for compatibility with the saved view indices.
        n = len(frames)
        pilot = set(np.linspace(0, n - 1, min(24, n)).round()) if split != "test" else set()
        for i, (frame, image, mask) in enumerate(frames):
            rows.append(dict(split=split, sequence=sequence, frame=frame,
                             image=image, mask=mask, pilot=str(int(i in pilot))))
    return rows


def check_split(rows):
    """Reject duplicate frames and sequences shared across splits."""
    owners = {}
    seen = set()
    for row in rows:
        sequence, split = row["sequence"], row["split"]
        if owners.setdefault(sequence, split) != split:
            raise ValueError(f"{sequence} occurs in more than one split")
        key = (sequence, row["frame"])
        if key in seen:
            raise ValueError(f"Duplicate frame {key}")
        seen.add(key)
    counts = Counter(row["split"] for row in rows)
    if counts != COUNTS:
        raise ValueError(f"Unexpected SOD split sizes {counts}")


def prepare():
    rows = index_archive()
    check_split(rows)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def records(split):
    if split not in COUNTS:
        raise ValueError(f"Unknown split {split}")
    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf8", newline="") as file:
            rows = list(csv.DictReader(file))
    else:
        rows = index_archive()
    check_split(rows)
    return [row for row in rows if row["split"] == split]


if __name__ == "__main__":
    print(f"Indexed {len(prepare())} frames in {MANIFEST}")
