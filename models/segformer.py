"""
I use SegFormer-B0 from Hugging Face Transformers with NVIDIA's Cityscapes weights.
I replace the classifier to predict off-road, road and obstacle pixels on SOD.
"""

from transformers import SegformerForSemanticSegmentation

from config import CHECKPOINTS

CITYSCAPES = CHECKPOINTS / "cityscapes"
LABELS = {0: "off-road", 1: "road", 2: "obstacle"}


def load(path=None, device="cpu"):
    """Start with a new SOD classifier or restore all three trained classes."""
    if path is None:
        model = SegformerForSemanticSegmentation.from_pretrained(
            CITYSCAPES, local_files_only=True, ignore_mismatched_sizes=True,
            num_labels=3, id2label=LABELS, label2id={v: k for k, v in LABELS.items()},
        )
    else:
        model = SegformerForSemanticSegmentation.from_pretrained(path, local_files_only=True)
        if model.config.num_labels != 3:
            raise ValueError(f"Expected a fine-tuned SOD model in {path}")
    return model.to(device)


def normalize(x):
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std
