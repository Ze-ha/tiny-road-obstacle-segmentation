"""
I compare models on the same two routes (slides 15–16).
The saved tables include the six RbA runs from the server.
"""
import argparse

from config import MEDIUM, RESULTS
from visualization.tables import TABLES, read, rebuild, save

# Slide 16 adds weather tests at full resolution to the clean sweep from slide 13.
MODELS = ("base20", "ft640", "ft960", "ft1280")


def collect_runs():
    """Keep fresh evaluations separate. Never fill gaps with old measurements."""
    rows = []
    for path in sorted((RESULTS / "runs").glob("*/test_*.csv")):
        for r in read(path):
            if r["condition"] in MEDIUM:
                rows.append({key: r[key] for key in (
                    "model", "source", "condition", "rule", "threshold", "tiny_hits",
                    "tiny_total", "hit_256_1023", "hit_1024plus", "fp_million", "iou")})
    if rows:
        save("new_runs.csv", rows)
        print(len(rows), "fresh results in", TABLES / "new_runs.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Read the original project logs again")
    parser.add_argument("--evaluate", action="store_true", help="Run the full-width B0 comparison")
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    if args.rebuild:
        rebuild()
    if args.evaluate:
        from evaluation.predict import evaluate
        for name in MODELS:
            if args.model is None or args.model == name:
                evaluate(name, width=1280, conditions=MEDIUM, native=True)

    clear = read(TABLES / "clear.csv")
    medium = read(TABLES / "medium.csv")
    print("Slide 15:", len(clear), "settings on clear frames")
    print("Slide 16:", len(medium), "settings on five views")
    print("Recorded tables:", TABLES)
    collect_runs()


if __name__ == "__main__":
    main()
