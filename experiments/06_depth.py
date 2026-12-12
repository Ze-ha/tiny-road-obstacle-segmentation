"""
I keep the 960 fine-tune and 1280 test width fixed (slide 14).
Only the mask rule changes. Missing depth stays in its own group.
"""
import argparse

from config import RESULTS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Recompute both rules on SOD")
    if parser.parse_args().evaluate:
        from evaluation.predict import evaluate
        for row in evaluate("ft960", width=1280, native=True, depth=True):
            print(row["rule"], {k: row.get("hit_" + k, 0) for k in ("near", "middle", "far", "unknown")})
    else:
        print((RESULTS / "tables/depth.csv").read_text(encoding="utf8"))
