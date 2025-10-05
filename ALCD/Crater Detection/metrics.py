


import torch

def dice_score(pred, target, eps=1e-7):
    """
    Computes the Dice coefficient.
    Args:
        pred: Predicted probabilities (float tensor, 0-1).
        target: Ground truth mask (float tensor, 0-Q1).
    """
    pred = pred.contiguous()
    target = target.contiguous()

    intersection = (pred * target).sum(dim=(2, 3))
    dice = (2. * intersection + eps) / (pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + eps)
    return dice.mean()


def iou_score(pred, target, eps=1e-7):
    """
    Computes the IoU (Jaccard index).
    """
    pred = pred.contiguous()
    target = target.contiguous()

    intersection = (pred * target).sum(dim=(2, 3))
    union = (pred + target).sum(dim=(2, 3)) - intersection
    iou = (intersection + eps) / (union + eps)
    return iou.mean()


def f1_score_pytorch(pred, target, eps=1e-7):
    """
    Computes F1, precision, recall (for binary masks).
    Thresholding happens here, since F1 is discrete.
    """
    pred = (pred > 0.5).float()
    target = target.float()

    tp = (pred * target).sum(dim=(2, 3))
    fp = (pred * (1 - target)).sum(dim=(2, 3))
    fn = ((1 - pred) * target).sum(dim=(2, 3))

    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)

    return f1.mean().item(), precision.mean().item(), recall.mean().item()
