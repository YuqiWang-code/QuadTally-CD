"""Paired frozen-head comparisons on LEVIR validation sources."""

from collections import Counter, defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from models.metrics import ChangeMetrics
from tools.run2b_decision import _pooled_f1


class SourceMetrics:
    """Pool tile counts by original image pair before resampling all arms together."""

    def __init__(self):
        self.sources = defaultdict(list)
        self.batches = defaultdict(list)

    @torch.no_grad()
    def update(self, name, logits, target, sources):
        batch, channels, h, w = logits.shape
        if channels != 4 or target.shape != (batch, 2 * h, 2 * w) or len(sources) != batch:
            raise ValueError("Expected four logits per 2×2 cell and one source per tile")
        truth = F.pixel_unshuffle(target[:, None], 2).bool()
        pred = logits.sigmoid() > .5
        k = truth.sum(1, keepdim=True)
        dims = (1, 2, 3)
        tp = (pred & truth).sum(dims)
        fp = (pred & ~truth).sum(dims)
        fn = (~pred & truth).sum(dims)
        tn = 4 * h * w - tp - fp - fn
        bg_fp = (pred & (k == 0)).sum(dims)
        change_fn = (~pred & (k == 4)).sum(dims)
        change_pixels = 4 * (k == 4).sum(dims)
        self.batches[name].append(torch.stack((tp, fp, fn, tn, bg_fp, change_fn, change_pixels), 1))
        self.sources[name].extend(sources)

    def compute(self, comparisons):
        """Return global metrics and paired percentile intervals. Positive net means fewer errors."""
        sizes = Counter(next(iter(self.sources.values())))
        n = len(sizes)
        draws = np.random.default_rng(36).multinomial(n, np.full(n, 1 / n), size=10000)
        weights = np.vstack((np.ones(n, dtype=np.int64), draws))
        metrics, estimates = {}, {}
        for name, sources in self.sources.items():
            if Counter(sources) != sizes:
                raise ValueError(f"Unpaired validation sources for {name}")
            _, ids = np.unique(sources, return_inverse=True)
            rows = np.zeros((n, 7), dtype=np.int64)
            np.add.at(rows, ids, torch.cat(self.batches[name]).cpu().numpy())
            totals = ChangeMetrics()
            totals.counts = torch.from_numpy(rows.sum(axis=0))
            metrics[name] = totals.compute()
            tp, fp, fn, _, bg, change, pixels = (weights @ rows).T
            estimates[name] = {
                "f1_pp": _pooled_f1(tp, fp, fn),
                "mixed_f1_pp": _pooled_f1(tp - pixels + change, fp - bg, fn - change),
                "pure_bg_fp": bg,
                "pure_change_fn": change,
                "net_corrected": -(fp + fn),
            }

        contrasts = {}
        for name, ref in comparisons:
            result = {}
            for key, values in estimates[name].items():
                delta = values - estimates[ref][key]
                result[key] = {"delta": delta[0].item(),
                               "percentile_95": np.quantile(delta[1:], [.025, .975]).tolist()}
            contrasts[f"{name}_minus_{ref}"] = result
        return metrics, contrasts
