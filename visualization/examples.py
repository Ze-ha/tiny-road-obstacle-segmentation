"""
I use the same frame for all six views. The mask stays fixed in weather
and follows the camera roll in the second figure.
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import ARCHIVE, MEDIUM, RESULTS
from data.dataset import SODDataset
from data.transforms import rotate

FIGURES = RESULTS / "figures"


def font(size):
    for name in ("segoeuib.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def grid(images, columns, filename):
    output = Image.new("RGB", (columns * 496 + 16, 332 * (len(images) // columns) + 16), "#F5F8FA")
    draw = ImageDraw.Draw(output)
    for i, (label, pixels) in enumerate(images):
        x, y = 16 + 496 * (i % columns), 16 + 332 * (i // columns)
        draw.text((x, y), label, font=font(23), fill="#173349")
        output.paste(Image.fromarray(pixels).resize((480, 270)), (x, y + 40))
    FIGURES.mkdir(exist_ok=True, parents=True)
    output.save(FIGURES / filename)


def palette(mask):
    """Show obstacles in orange and ignored pixels in grey."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgb[mask == 0] = (25, 47, 67)
    rgb[mask == 1] = (108, 177, 178)
    rgb[mask == 2] = (255, 86, 35)
    rgb[mask == 255] = (221, 225, 228)
    return rgb


def prediction(rgb, mask):
    """Save the argmax mask and overlay it on the original frame."""
    import torch
    from evaluation.predict import b0_scores
    from models.segformer import load

    model = load(ARCHIVE["ft960"], "cuda" if torch.cuda.is_available() else "cpu").eval()
    pred = b0_scores(model, [rgb], 1280)[0] > 0
    overlay = rgb.copy()
    overlay[pred] = (255, 86, 35)
    folder = RESULTS / "predictions"
    folder.mkdir(exist_ok=True, parents=True)
    Image.fromarray(pred).save(folder / "ft960_argmax.png")
    grid([("Ground truth", palette(mask)), ("Argmax on RGB", overlay)], 2, "prediction.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true", help="Load the archived slide 14 model")
    args = parser.parse_args()
    test = SODDataset("test", width=1280)
    for i, row in enumerate(test.rows):
        if row["sequence"] == "vindhya_2" and int(row["frame"]) == 673:
            break
    else:
        raise ValueError("Missing example frame 673 from vindhya_2")
    views = [("Original", test.image(i))]
    for view in MEDIUM[1:]:
        title = view.removesuffix("_medium").replace("_", " ").capitalize()
        views.append((title + " / medium", test.image(i, view)))
    views.append(("Depth-based fog", test.image(i, "depth_fog")))
    grid(views, 3, "weather.png")

    rgb, mask = test.pair(i)
    image, labels = rotate(rgb, mask, 7)
    grid([("Original", rgb), ("Roll +7 degrees", image), ("Ground truth", palette(mask)),
          ("Rotated GT / grey = ignore", palette(labels))], 2, "rotation.png")
    if args.predict:
        prediction(rgb, mask)


if __name__ == "__main__":
    main()
