"""
On slide 10 I compare four training choices on clear validation frames (E05).
I test rotation on unseen routes with two batch-4 models (E06).
The last two runs isolate the loss terms from slide 7 (E04).
"""

from config import MEDIUM
from training.train import select, settings, train

# Left table: all four models see 640 x 360 images for four epochs.
VALIDATION = [
    settings("clean_b8"),
    settings("weather_b8", weather=True),
    settings("rotate_b8", rotate=True),
    settings("weather_rotate_b8", weather=True, rotate=True),
]

# Right table: fit the threshold on medium rain, then freeze it for all five views.
TEST = [
    settings("weather_b4", batch=4, weather=True),
    settings("weather_rotate_b4", batch=4, weather=True, rotate=True),
]

# Extra controls for the loss on slide 7. Compare these with clean_b8 above.
LOSSES = [settings("clean_ce", loss="ce"), settings("clean_wce", loss="wce")]


def main():
    """Use argmax for the validation pilot and a rain cutoff for the test pair."""
    args, runs = select(VALIDATION + TEST + LOSSES, __doc__)
    for run in runs:
        if args.train:
            train(run)
        if args.evaluate:
            from evaluation.predict import evaluate

            if run in TEST:
                evaluate(run["name"], rule="rain100", conditions=MEDIUM)
            else:
                evaluate(run["name"], rule="argmax")


if __name__ == "__main__":
    main()
