"""Paired pixel corrections and fixed-count ranking effects for Run4-A."""

import torch
from torch.nn import functional as F


def _ranks(scores):
    """Descending ranks from six pairwise comparisons, earlier positions win ties."""
    a, b, c, d = scores.unbind(1)
    ab, ac, ad = (b > a).byte(), (c > a).byte(), (d > a).byte()
    bc, bd, cd = (c > b).byte(), (d > b).byte(), (d > c).byte()
    return torch.stack((ab + ac + ad, 1 - ab + bc + bd,
                        2 - ac - bc + cd, 3 - ad - bd - cd), dim=1)


@torch.no_grad()
def edit_counts(u, z, target):
    """Additive device counts for [B,4,H,W] logits and [B,2H,2W] binary labels.

    For both predicted counts, replace u's ranking with z's on mixed cells.
    Swaps count incoming positions once. Only the two transition counts use cells.
    """
    truth = F.pixel_unshuffle(target[:, None], 2).bool()
    base, pred = u.sigmoid() > .5, z.sigmoid() > .5
    k = truth.sum(1, keepdim=True)
    mixed = (k > 0) & (k < 4)
    ku, kz = base.sum(1, keepdim=True), pred.sum(1, keepdim=True)
    before, after = (ku - k).abs(), (kz - k).abs()
    whole = (after == 4).sum() * 4
    wrong = pred != truth
    pure_wrong = wrong & ~mixed

    # Distance to the opposite label within the tile, as in Run3-B.
    labels = torch.stack((target, 1 - target), dim=1)
    near = F.max_pool2d(labels, 5, 1, 2).amin(1, keepdim=True) > 0
    added, removed = pred & ~base, base & ~pred
    result = {
        "corrected_add": (added & truth).sum(),
        "broken_add": (added & ~truth).sum(),
        "corrected_remove": (removed & ~truth).sum(),
        "broken_remove": (removed & truth).sum(),
        "whole_to_correct_cells": ((before == 4) & (after == 0)).sum(),
        "correct_to_whole_cells": ((before == 0) & (after == 4)).sum(),
        "whole_errors": whole,
        "partial_errors": pure_wrong.sum() - whole,
        "pure_band_1_2_errors": (pure_wrong & F.pixel_unshuffle(near, 2)).sum(),
        "mixed_errors": (wrong & mixed).sum(),
    }
    result["corrected"] = result["corrected_add"] + result["corrected_remove"]
    result["broken"] = result["broken_add"] + result["broken_remove"]

    rank_u, rank_z = _ranks(torch.cat((u, z))).chunk(2)
    for key, old, new in (("rank_at_u_", base, rank_z < ku),
                          ("rank_at_z_", rank_u < kz, pred)):
        incoming = new & ~old & mixed
        gained = (incoming & truth).sum()
        lost = (old & ~new & mixed & truth).sum()
        result[key + "swaps"] = incoming.sum()
        result[key + "gained_tp"] = gained
        result[key + "lost_tp"] = lost
        result[key + "net_tp"] = gained - lost
    return result
