"""
I use one SegFormer training loop for the pilots, weather runs and width study.
Each experiment picks the starting model, input size and augmentations.
"""

import argparse
import json

from config import ARCHIVE, CHECKPOINTS, SEED


def settings(name, epochs=4, width=640, batch=8, weather=False, rotate=False,
             loss="wce_dice", start="cityscapes"):
    return {
        "name": name,
        "epochs": epochs,
        "width": width,
        "batch": batch,
        "weather": weather,
        "rotate": rotate,
        "loss": loss,
        "start": start,
    }


def select(runs, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", choices=[run["name"] for run in runs])
    parser.add_argument("--train", action="store_true", help="Fit the selected models")
    parser.add_argument("--evaluate", action="store_true", help="Score saved checkpoints")
    args = parser.parse_args()
    if args.model:
        runs = [run for run in runs if run["name"] == args.model]

    if not args.train and not args.evaluate:
        print(description.strip())
        for run in runs:
            print(run["name"], run["epochs"], "epochs at width", run["width"], "batch", run["batch"])
            print("  Weather:", run["weather"], " Rotation:", run["rotate"],
                  " Loss:", run["loss"], " Start:", run["start"])
    return args, runs


def starting_weights(name):
    if name == "cityscapes":
        return None
    source = CHECKPOINTS / "new" / name
    if not (source / "model.safetensors").is_file():
        source = ARCHIVE[name]
    if not (source / "model.safetensors").is_file():
        raise FileNotFoundError(f"Train {name} first, or provide its saved weights.")
    return source


def read_batch(data, ids, views, device):
    """Load the assigned weather views and normalize the RGB batch."""
    import numpy as np
    import torch
    from data.weather import TRAIN_VIEWS
    from models.segformer import normalize

    images = []
    masks = []
    for i in ids:
        view = TRAIN_VIEWS[views[i]]
        image, mask = data.pair(i, view)
        images.append(image)
        masks.append(mask)
    rgb = torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2)
    gt = torch.from_numpy(np.stack(masks)).to(device, dtype=torch.long)
    return normalize(rgb.float() / 255), gt


def train(run):
    """Train one model and save its weights, settings and epoch losses."""
    import numpy as np
    import torch
    from torch.nn import functional as F

    from data.dataset import SODDataset
    from data.transforms import rotate_batch
    from data.weather import TRAIN_VIEWS, schedule
    from models.segformer import load
    from training.losses import segmentation_loss

    name = run["name"]
    epochs = run["epochs"]
    batch_size = run["batch"]
    start_model = run["start"]
    folder = CHECKPOINTS / "new" / name
    source = starting_weights(start_model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The batch-4 pilot and base20 used FP32 and a different shuffle.
    archived = batch_size == 4
    bf16 = not archived and device == "cuda" and torch.cuda.is_bf16_supported()
    # For the three 8-epoch runs I accumulated four pairs per optimizer step.
    micro = batch_size
    if start_model == "base20":
        micro = 2
    details = run.copy()
    details["seed"] = SEED
    details["microbatch"] = micro
    details["lr"] = 0.0001
    details["weight_decay"] = 0.01
    details["precision"] = "bf16" if bf16 else "fp32"
    details["source"] = str(source or start_model)
    record = folder / "training.json"
    if (folder / "model.safetensors").exists():
        if record.exists() and json.loads(record.read_text())["settings"] == details:
            print(f"Using completed run {name}")
            return
        raise ValueError(f"Refusing to overwrite different weights in {folder}")

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("high" if bf16 and start_model == "cityscapes" else "highest")
    model = load(source, device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=details["lr"], weight_decay=details["weight_decay"])
    data = SODDataset("train", width=run["width"])
    plan = np.zeros((epochs, len(data)), dtype=int)
    if run["weather"]:
        plan = schedule(len(data), epochs, SEED, archive=archived)

    shuffle = np.random.default_rng(SEED)
    history = []
    for epoch in range(epochs):
        if not archived:
            shuffle = np.random.default_rng(SEED + 1009 * epoch)
        order = shuffle.permutation(len(data))
        rng = np.random.default_rng(SEED + 3407 * epoch)
        total = 0
        for offset in range(0, len(data), batch_size):
            batch = order[offset:offset + batch_size]
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(batch), micro):
                ids = batch[start:start + micro]
                x, gt = read_batch(data, ids, plan[epoch], device)
                if run["rotate"]:
                    x, gt = rotate_batch(x, gt, rng)

                with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                    logits = model(x).logits
                logits = F.interpolate(logits.float(), gt.shape[-2:], mode="bilinear", align_corners=False)
                loss = segmentation_loss(logits, gt, run["loss"])
                (loss * (len(ids) / len(batch))).backward()
                total += loss.detach() * len(ids)
            optimizer.step()

        counts = np.bincount(plan[epoch], minlength=4).tolist()
        history.append(dict(epoch=epoch + 1, loss=float(total) / len(data),
                            views=dict(zip(TRAIN_VIEWS, counts))))
        print(name, history[-1], flush=True)

    model.save_pretrained(folder, safe_serialization=True)
    record.write_text(json.dumps(dict(settings=details, history=history), indent=2))
    torch.set_float32_matmul_precision("highest")  # Evaluation uses FP32.
