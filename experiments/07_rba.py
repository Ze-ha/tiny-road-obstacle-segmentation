"""
Slides 15 and 16. I cross two training sets with three ways of framing each image.
All six runs use 25 epochs at 1280 px. The numbers match my server runs.
"""
import argparse

from config import MEDIUM

# Each row selects mixed weather and one geometric transform.
RUNS = {
    13: (False, "native"),
    14: (False, "rotate"),
    15: (False, "scale"),
    16: (True, "native"),
    17: (True, "rotate"),
    18: (True, "scale"),
}


def evaluate(arm):
    """Test one pair of tuned heads on clear and medium-weather frames."""
    from evaluation.predict import benchmark
    from models.rba import predictor

    benchmark(f"rba{arm}", predictor(arm), conditions=MEDIUM, native=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[f"rba{arm}" for arm in RUNS])
    parser.add_argument("--train", action="store_true", help="Fine-tune one pair of heads.")
    parser.add_argument("--evaluate", action="store_true", help="Load trained heads.")
    args = parser.parse_args()
    if not args.train and not args.evaluate:
        print(__doc__.strip())
        for arm, (mixed, geometry) in RUNS.items():
            images = "weather" if mixed else "clean"
            print(f"E14  rba{arm} | {images:7s} | {geometry}")
        return
    if not args.model:
        parser.error("Choose a run with --model, e.g. --model rba15")
    arm = int(args.model.removeprefix("rba"))
    if args.train:
        from models.rba import train

        mixed, geometry = RUNS[arm]
        train(arm, mixed, geometry)
    if args.evaluate:
        evaluate(arm)


if __name__ == "__main__":
    main()
