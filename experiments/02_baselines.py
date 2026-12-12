"""
Slides 6, 7, 15 and 16. I first try a forest trained on SOD pixels.
Then I check whether adding DetSeg-R boxes helps pretrained RbA.
"""
import argparse

from config import MEDIUM

FORESTS = ("rf_clean", "rf_weather")
REFERENCES = ("rba", "detseg_rba")


def evaluate(name):
    """Compare forest voting rules or test an anomaly model across five views."""
    from evaluation.predict import benchmark
    if name in FORESTS:
        from models import random_forest

        predict = random_forest.predictor(name)
        for rule in ("majority", "clear50"):
            benchmark(name, predict, rule=rule)
    else:
        from models import detseg, rba

        predict = rba.predictor() if name == "rba" else detseg.predictor()
        benchmark(name, predict, conditions=MEDIUM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=FORESTS + REFERENCES)
    parser.add_argument("--train", action="store_true", help="Fit one 32-tree forest.")
    parser.add_argument("--evaluate", action="store_true", help="Run one baseline.")
    args = parser.parse_args()
    if (args.train or args.evaluate) and not args.model:
        parser.error("Choose a baseline with --model.")
    if args.train:
        if args.model not in FORESTS:
            parser.error("Use 07_rba to fine-tune RbA. This comparison uses pretrained weights.")
        from models.random_forest import train

        train(args.model)
    if args.evaluate:
        evaluate(args.model)
    if not args.train and not args.evaluate:
        print(__doc__.strip())
        print("E02  rf_clean / rf_weather   | clear images, majority and clear50")
        print("E03  rba / detseg_rba        | clear + four medium weather views, clear50")


if __name__ == "__main__":
    main()
