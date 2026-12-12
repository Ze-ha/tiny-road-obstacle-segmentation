"""
I use weighted cross-entropy and obstacle Dice for SegFormer.
For RbA I penalize low obstacle scores and high background scores separately.
"""

from torch.nn import functional as F


def segmentation_loss(logits, gt, loss="wce_dice"):
    if loss not in ("ce", "wce", "wce_dice"):
        raise ValueError(loss)
    weights = None if loss == "ce" else logits.new_tensor([1, 1, 14.5625782])
    ce = F.cross_entropy(logits, gt, weight=weights, ignore_index=255)
    if loss != "wce_dice":
        return ce

    prob = logits.softmax(dim=1)[:, 2] * (gt != 255)
    obstacle = gt == 2
    overlap = (prob * obstacle).sum()
    # here we do dice loss, which kind of borrowing ideas from IoU
    dice = (2 * overlap + 1) / (prob.sum() + obstacle.sum() + 1)
    return ce + 0.5 * (1 - dice)


def rba_loss(score, gt):
    """Push obstacle scores above -0.1 and road and off-road scores below -1."""
    obstacle = gt == 2
    background = (gt == 0) | (gt == 1)
    missed = F.relu(-0.1 - score).square() * obstacle
    extra = F.relu(score + 1).square() * background
    # Average each class separately so the road doesn't dominate.
    return (missed.sum() / obstacle.sum().clamp_min(1)
            + extra.sum() / background.sum().clamp_min(1))
