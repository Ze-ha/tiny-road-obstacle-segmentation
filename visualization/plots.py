"""I plot the saved runs so I can compare test widths and inspect the training loss."""

import json

from PIL import Image, ImageDraw

from config import ARCHIVE
from visualization.examples import FIGURES, font
from visualization.tables import TABLES, read


def plot(series, title, xlabels, ymax, filename):
    canvas = Image.new("RGB", (1020, 560), "#F5F8FA")
    draw = ImageDraw.Draw(canvas)
    draw.text((44, 28), title, font=font(30), fill="#173349")
    for i in range(5):
        y = 470 - i * 90
        draw.line((90, y, 782, y), fill="#CCD7DF", width=2)
        draw.text((77, y), f"{ymax * i / 4:g}", font=font(18), anchor="rm", fill="#173349")
    for i, label in enumerate(xlabels):
        x = 90 + 692 * i / (len(xlabels) - 1)
        draw.text((x, 498), label, font=font(18), anchor="mm", fill="#173349")

    colors = ["#586B83", "#00756E", "#B4441C", "#6251AA"]
    for i, (name, values) in enumerate(series.items()):
        points = [(90 + 692 * j / (len(values) - 1), 470 - 360 * v / ymax)
                  for j, v in enumerate(values)]
        draw.line(points, fill=colors[i], width=4)
        for x, y in points:
            draw.ellipse((x-4, y-4, x+4, y+4), fill=colors[i])
        draw.text((823, 123 + 41 * i), name, font=font(21), fill=colors[i])
    FIGURES.mkdir(exist_ok=True, parents=True)
    canvas.save(FIGURES / filename)


if __name__ == "__main__":
    widths = {}
    for row in read(TABLES / "resolution.csv"):
        widths.setdefault(row["model"], []).append(int(row["tiny_hits"]))
    plot(widths, "Tiny hits out of 942 by test width", ["640 px", "960 px", "1280 px"],
         300, "resolution.png")

    loss = {}
    for name in ("clean32", "weather32"):
        path = ARCHIVE[name] / "complete.json"
        if path.exists():
            history = json.loads(path.read_text())["history"]
            loss[name] = [row["loss"] for row in history]
    if loss:
        labels = [str(e) if e == 1 or e % 4 == 0 else "" for e in range(1, 33)]
        plot(loss, "Training loss by epoch", labels, 1, "loss.png")
