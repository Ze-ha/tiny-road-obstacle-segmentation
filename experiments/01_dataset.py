"""
I check the sequence split and count obstacles before resizing anything (slide 8).
The depth counts tell me how many regions I can use for slide 14.
"""
from collections import Counter

from config import RESULTS
from data.prepare import prepare
from data.dataset import SODDataset
from evaluation.depth import groups
from evaluation.metrics import BINS, regions
import numpy as np


def main():
    rows = prepare()
    print(Counter(row["split"] for row in rows))
    test = SODDataset("test", width=1280)
    sizes, depths = Counter(), Counter()
    for i in range(len(test)):
        pos, region, area = regions(test.mask(i))
        for index in np.digitize(area, [32, 64, 256, 1024]):
            sizes[BINS[index]] += 1
        depths.update(groups(test.depth(i), pos, region, area))

    path = RESULTS / "tables/dataset.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf8") as file:
        print("group,regions", file=file)
        for group in BINS + ("near", "middle", "far", "unknown"):
            print(group, sizes[group] + depths[group], sep=",", file=file)
    print(path.read_text())


if __name__ == "__main__":
    main()
