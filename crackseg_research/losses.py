"""Imbalance-aware segmentation and topology losses."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def soft_skeleton(x: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    """Differentiable morphological skeleton approximation used by clDice."""
    x = x.float().clamp(0.0, 1.0)

    def erode(t: torch.Tensor) -> torch.Tensor:
        return -F.max_pool2d(-t, kernel_size=3, stride=1, padding=1)

    def dilate(t: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(t, kernel_size=3, stride=1, padding=1)

    current = x
    opened = dilate(erode(current))
    skeleton = F.relu(current - opened)
    for _ in range(iterations):
        current = erode(current)
        opened = dilate(erode(current))
        delta = F.relu(current - opened)
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton.clamp(0.0, 1.0)


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probability = logits.float().sigmoid()
    dims = (1, 2, 3)
    intersection = (probability * target).sum(dims)
    denominator = probability.sum(dims) + target.sum(dims)
    return (1.0 - (2.0 * intersection + eps) / (denominator + eps)).mean()


def cldice_loss(logits: torch.Tensor, target: torch.Tensor, iterations: int = 10,
                eps: float = 1e-6) -> torch.Tensor:
    prediction = logits.float().sigmoid()
    target = target.float()
    skel_prediction = soft_skeleton(prediction, iterations)
    skel_target = soft_skeleton(target, iterations).detach()
    precision = ((skel_prediction * target).sum((1, 2, 3)) + eps) / (skel_prediction.sum((1, 2, 3)) + eps)
    sensitivity = ((skel_target * prediction).sum((1, 2, 3)) + eps) / (skel_target.sum((1, 2, 3)) + eps)
    score = 2.0 * precision * sensitivity / (precision + sensitivity + eps)
    return (1.0 - score).mean()


class CrackTopologyLoss(nn.Module):
    def __init__(self, skeleton_iterations: int = 10, variant: str = "full"):
        super().__init__()
        self.skeleton_iterations = skeleton_iterations
        self.variant = variant

    def forward(self, outputs: dict[str, torch.Tensor], target: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        target = target.float()
        main_logits = outputs["mask"]
        bce = F.binary_cross_entropy_with_logits(main_logits.float(), target)
        dice = soft_dice_loss(main_logits, target)
        if self.variant == "unet":
            total = 0.5 * bce + 0.5 * dice
            zero = total.detach() * 0.0
            return total, {"bce": bce.detach(), "dice": dice.detach(), "cldice": zero,
                           "skeleton": zero, "aux": zero}
        if self.variant == "no_topology":
            aux_bce = F.binary_cross_entropy_with_logits(outputs["aux"].float(), target)
            aux_dice = soft_dice_loss(outputs["aux"], target)
            total = 0.45 * bce + 0.40 * dice + 0.15 * (aux_bce + aux_dice)
            zero = total.detach() * 0.0
            return total, {"bce": bce.detach(), "dice": dice.detach(), "cldice": zero,
                           "skeleton": zero, "aux": (aux_bce + aux_dice).detach()}
        topology = cldice_loss(main_logits, target, self.skeleton_iterations)
        skeleton_target = soft_skeleton(target, self.skeleton_iterations).detach()
        skeleton_bce = F.binary_cross_entropy_with_logits(outputs["skeleton"].float(), skeleton_target)
        aux_bce = F.binary_cross_entropy_with_logits(outputs["aux"].float(), target)
        aux_dice = soft_dice_loss(outputs["aux"], target)
        total = 0.35 * bce + 0.25 * dice + 0.25 * topology + 0.10 * skeleton_bce + 0.05 * (aux_bce + aux_dice)
        return total, {"bce": bce.detach(), "dice": dice.detach(), "cldice": topology.detach(),
                       "skeleton": skeleton_bce.detach(), "aux": (aux_bce + aux_dice).detach()}


@torch.no_grad()
def batch_metrics(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5,
                  skeleton_iterations: int = 10) -> dict[str, torch.Tensor]:
    pred = logits.float().sigmoid() >= threshold
    truth = target >= 0.5
    pred_f, truth_f = pred.float(), truth.float()
    dims = (1, 2, 3)
    tp = (pred & truth).sum(dims).float()
    fp = (pred & ~truth).sum(dims).float()
    fn = (~pred & truth).sum(dims).float()
    eps = 1e-7
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    skel_p = soft_skeleton(pred_f, skeleton_iterations)
    skel_t = soft_skeleton(truth_f, skeleton_iterations)
    topo_precision = ((skel_p * truth_f).sum(dims) + eps) / (skel_p.sum(dims) + eps)
    topo_recall = ((skel_t * pred_f).sum(dims) + eps) / (skel_t.sum(dims) + eps)
    cldice = (2 * topo_precision * topo_recall + eps) / (topo_precision + topo_recall + eps)
    return {"dice": dice, "iou": iou, "precision": precision, "recall": recall, "cldice": cldice}

