"""SChanger deep supervision and 2×2 changed-pixel count supervision."""

import torch
from torch.nn import functional as F


def change_loss(output, target, mixed_weight=0.1):
    """Sum BCE and batch Dice over all maps; target is a binary [B,H,W] mask."""
    logits = torch.cat((output["logits"], *output["maps"]), dim=1).float()
    y = target.unsqueeze(1).float()
    dims = (0, 2, 3)
    bce = F.binary_cross_entropy_with_logits(logits, y.expand_as(logits), reduction="none")
    p = logits.sigmoid()
    dice = 1 - (2 * (p * y).sum(dims) + 1e-7) / (p.sum(dims) + y.sum() + 1e-7)
    loss = bce.mean(dims).sum() + dice.sum()
    if "logq" in output:
        k = F.pixel_unshuffle(y, 2).sum(1).long()
        if torch.are_deterministic_algorithms_enabled():
            nll = -output["logq"].gather(1, k.unsqueeze(1)).squeeze(1)
        else:
            nll = F.nll_loss(output["logq"], k, reduction="none")
        mixed = (k > 0) & (k < 4)
        loss = loss + 0.2 * nll.mean() + mixed_weight * (nll * mixed).sum() / mixed.sum().clamp_min(1)
    return loss
