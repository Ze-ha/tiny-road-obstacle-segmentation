"""
I rebuild the slide tables from the recorded runs. New evaluations go to
results/runs so I can compare them without changing the reported numbers.
"""

import csv
import json

from config import ALL, ORIGINAL_RUNS, MEDIUM, PROJECT, RESULTS

STUDY = PROJECT / "results/research10h"
OUTPUT = PROJECT / "output"
TABLES = RESULTS / "tables"
SCORES = PROJECT / "results/final_study/scores"
SCALE = {"base20": "base20", "ft640": "whole_640_e8", "ft960": "whole_960_e8",
         "ft1280": "whole_native_e8"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save(name, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / name).open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def find_row(rows, filters):
    for row in rows:
        matches = True
        for column, value in filters.items():
            if row[column] != value:
                matches = False
                break
        if matches:
            return row
    raise ValueError(f"No recorded result for {filters}")


def pilot():
    # The rotation checkpoints on the left were saved during the 32-epoch runs.
    """Separate the two slide 10 pilots from the loss and depth-fog controls."""
    left = []
    for name in ("clean_b8", "weather_b8", "rotate_b8", "weather_rotate_b8", "clean_ce", "clean_wce"):
        folder = ORIGINAL_RUNS[name].name
        if "rotate" in name:
            rows = read(STUDY / "long_training/validation" / folder / "original_summary.csv")
            row = find_row(rows, {"sequence": "ALL", "rule": "argmax"})
            fp = row["fp_million"]
        else:
            rows = read(SCORES / (folder + "--single") / "val/summary.csv")
            row = find_row(rows, {"sequence": "ALL", "condition": "original", "operating_point": "default"})
            fp = row["fp_mpx"]
        left.append(dict(model=name, tiny_hits=row["tiny_hits"], fp_million=round(float(fp), 1)))
    save("pilot_val.csv", left[:4])
    save("loss.csv", left[4:] + [left[0]])

    right = []
    for name in ("weather_b4", "weather_rotate_b4"):
        folder = ORIGINAL_RUNS[name].name + "--single"
        rows = read(SCORES / folder / "test_extended/summary.csv")
        for view in MEDIUM + ["depth_fog"]:
            row = find_row(rows, {"condition": view, "sequence": "ALL", "operating_point": "100"})
            right.append(dict(model=name, condition=view, tiny_hits=row["tiny_hits"],
                              fp_million=round(float(row["fp_mpx"]), 1)))
    save("pilot_test.csv", [r for r in right if r["condition"] != "depth_fog"])
    save("depth_fog.csv", [r for r in right if r["condition"] == "depth_fog"])


def weather():
    """Extract all 13 views and the size breakdown for medium fog."""
    rows = read(STUDY / "weather_severity/summary.csv")
    scores = []
    for arm in ("clean", "weather"):
        for view in ALL:
            row = find_row(rows, {"arm": arm, "condition": view, "sequence": "ALL",
                                  "operating_point": "val_original50"})
            scores.append(dict(model=arm + "32", condition=view, tiny_hits=row["tiny_hits"],
                               medium_hits=row["hit_256_1023"], large_hits=row["hit_1024plus"],
                               fp_million=round(float(row["fp_mpx"]), 1)))
    save("weather.csv", scores)
    save("fog.csv", [r for r in scores if r["condition"] == "fog_medium"])


def resolution():
    """Use the cutoff calibrated for each checkpoint and test width."""
    scores = []
    for name, folder in SCALE.items():
        for width in (640, 960, 1280):
            path = STUDY / "scale/evaluation" / folder / "test" / f"single{width}/original/summary.csv"
            row = find_row(read(path), {"rule": "own_val_original50", "sequence": "ALL"})
            scores.append(dict(model=name, width=width, tiny_hits=row["tiny_hits"],
                               medium_hits=row["hits_256_1023"], large_hits=row["hits_1024plus"],
                               fp_million=round(float(row["fp_million"]), 1),
                               iou_pct=round(100 * float(row["iou"]), 1)))
    save("resolution.csv", scores)


def depth():
    """Compare the two mask rules on the same 960-wide fine-tune."""
    rows = read(PROJECT / "results/relative_depth_comparison/comparison.csv")
    scores = []
    for rule in ("argmax", "val50"):
        group = [r for r in rows if "whole_960" in r["checkpoint"]
                 and r["rule"] == rule and r["scope"] == "all"]
        hits = {r["group"]: int(r["hits"]) for r in group}
        row = {"rule": "clear50" if rule == "val50" else rule}
        for name in ("near", "middle", "far", "unknown"):
            row[name] = hits[name]
        row["fp_million"] = round(float(group[0]["test_fp_million"]), 1)
        scores.append(row)
    save("depth.csv", scores)


def comparison():
    """Check the four full-width B0 rows against the individual weather runs."""
    clear = read(OUTPUT / "heldout_clear_updated.csv")
    weather_rows = read(OUTPUT / "sod_weather_comparison.csv")
    # The early weather spreadsheet had gaps. Verify the four later B0 rows
    # against the individual runs before using the final table.
    for name, folder in SCALE.items():
        tag = "base (" if name == "base20" else f"+ 8 epochs at {name[2:]} px"
        for row in weather_rows:
            if tag in row["Model / training"]:
                break
        else:
            raise ValueError(f"Missing weather results for {name}")
        for view, column in zip(MEDIUM[1:], ("Rain", "Fog", "Snow", "Low light"), strict=True):
            path = OUTPUT / "base_weather_cells" / f"{folder}_{view}.json"
            result = json.loads(path.read_text())
            if row[column] != f"{result['tiny_hits']} / {result['fp_million']:.1f}":
                raise ValueError(f"Weather table disagrees with {path}")
    # Slides 15 and 16 list SegFormer before the anomaly models.
    def family(row):
        name = row["Model / training"]
        if name.startswith("RF,"):
            return 0
        if name.startswith("B0"):
            return 1
        return 2

    clear.sort(key=family)
    weather_rows.sort(key=family)
    save("clear.csv", clear)
    save("medium.csv", weather_rows)


def rebuild():
    pilot()
    weather()
    resolution()
    depth()
    comparison()
    print("Rebuilt the recorded results in", TABLES)


if __name__ == "__main__":
    rebuild()
