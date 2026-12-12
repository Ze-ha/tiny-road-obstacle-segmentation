"""
I train both models with rotation for 32 epochs, changing only the weather (E07).
Slide 11 compares 13 views (E08). Slide 12 groups the medium-fog hits by size (E09).
"""

from config import ALL
from training.train import select, settings, train

RUNS = [
    settings("clean32", epochs=32, rotate=True),
    settings("weather32", epochs=32, rotate=True, weather=True),
]


def main():
    args, runs = select(RUNS, __doc__)
    for run in runs:
        if args.train:
            train(run)
        if args.evaluate:
            from evaluation.predict import evaluate

            # Both models use a full view and four overlapping crops.
            evaluate(run["name"], mode="tile", rule="clear50", conditions=ALL)


if __name__ == "__main__":
    main()
