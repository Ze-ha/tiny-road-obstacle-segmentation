"""
On slide 13 I fine-tune the same base model at three training widths (E10).
I test all four checkpoints at 640, 960 and 1280 px (E11).
"""

from training.train import select, settings, train

WIDTHS = (640, 960, 1280)
BASE = settings("base20", epochs=20, batch=4, weather=True, rotate=True)
# Only clean frames for the extra eight epochs. No rotation.
FINE_TUNING = [
    settings("ft640", epochs=8, width=640, start="base20"),
    settings("ft960", epochs=8, width=960, start="base20"),
    settings("ft1280", epochs=8, width=1280, start="base20"),
]


def main():
    """Calibrate each checkpoint separately at each of the three test widths."""
    args, runs = select([BASE] + FINE_TUNING, __doc__)
    for run in runs:
        if args.train:
            train(run)
        if args.evaluate:
            from evaluation.predict import evaluate

            # Each checkpoint and test width gets its own validation threshold.
            for width in WIDTHS:
                evaluate(run["name"], width=width, native=True, rule="clear50")


if __name__ == "__main__":
    main()
