"""
I try a separate fog simulation using registered depth (slide 8).
I reuse the two pilot models and their medium-rain validation cutoffs.
"""
import argparse

from config import RESULTS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    if parser.parse_args().evaluate:
        from evaluation.predict import evaluate
        for name in ("weather_b4", "weather_rotate_b4"):
            evaluate(name, rule="rain100", conditions=("depth_fog",))
    else:
        print((RESULTS / "tables/depth_fog.csv").read_text(encoding="utf8"))
