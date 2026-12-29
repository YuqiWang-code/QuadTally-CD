"""Run3-B binary-mask evaluation with paired LEVIR source counts."""

from itertools import groupby

import torch
from torch.nn import functional as F

from models.metrics import ChangeMetrics
from tools.run2a_source_pairs import COUNTS


def _bands(y):
    """Run3-A tile-local distance bands: 1–2, 3–8, or farther/absent."""
    pair = torch.stack((y, 1 - y), dim=1)
    distance = (F.max_pool2d(pair, 5, 1, 2).amin(1) == 0).float()
    distance += (F.max_pool2d(pair, 17, 1, 8).amin(1) == 0).float()
    return F.pixel_unshuffle(distance[:, None], 2)


class _Diagnostics:
    def __init__(self, device):
        self.confusion = torch.zeros(5, 5, device=device, dtype=torch.long)
        self.edits = torch.zeros(5, 8, device=device, dtype=torch.long)
        self.bands = torch.zeros(2, 3, device=device, dtype=torch.long)
        self.retained = torch.zeros(4, device=device, dtype=torch.long)

    def update(self, cells, base, target, k, distance, on_hits, unique):
        n, b = cells.sum(1, keepdim=True), base.sum(1, keepdim=True)
        levels = torch.arange(5, device=k.device)[None, :, None, None]
        regions = k == levels
        # Rows are true K, columns are selected counts. Keep all sums on device.
        self.confusion += (regions[:, :, None] & (n == levels)[:, None]).sum((0, 3, 4))
        added, removed = cells & ~base, base & ~cells
        wrong = cells != target
        edits = (wrong, added & target, added & ~target, removed & ~target, removed & target,
                 n > b, n < b, (cells != base).any(1, keepdim=True))
        self.edits += torch.stack([(regions * field.sum(1, keepdim=True)).sum((0, 2, 3))
                                   for field in edits], dim=1)
        for band in range(3):
            errors = wrong & (distance == band)
            self.bands[0, band] += (errors & (k == 0)).sum()
            self.bands[1, band] += (errors & (k == 4)).sum()
        self.retained += torch.stack((on_hits.sum(), (on_hits & cells).sum(),
                                      unique.sum(), (unique & cells).sum()))

    def compute(self, reference):
        confusion = self.confusion.tolist()
        mixed = sum(sum(confusion[k]) for k in (1, 2, 3))
        error = sum(abs(j - k) * confusion[k][j] for k in (1, 2, 3) for j in range(5))
        correct = sum(confusion[k][k] for k in (1, 2, 3))
        hits, kept, unique, preserved = self.retained.tolist()
        by_k = []
        for k, (errors, tp, fp, tn, fn, more, fewer, changed) in enumerate(self.edits.tolist()):
            by_k.append({
                "k": k, "errors": errors, "corrected": tp + tn, "broken": fp + fn,
                "net_corrected": tp + tn - fp - fn, "added_pixels": tp + fp, "removed_pixels": tn + fn,
                "corrected_add": tp, "broken_add": fp, "corrected_remove": tn, "broken_remove": fn,
                "more_cells": more, "fewer_cells": fewer, "changed_cells": changed,
            })
        return {
            "count_confusion": confusion, "mixed_cells": mixed,
            "mixed_count_mae": error / mixed if mixed else None,
            "mixed_count_accuracy": correct / mixed if mixed else None,
            f"by_k_vs_{reference}": by_k,
            f"changes_vs_{reference}": {key: sum(row[key] for row in by_k) for key in by_k[0] if key != "k"},
            "pure_bg_fp_bands": self.bands[0].tolist(), "pure_change_fn_bands": self.bands[1].tolist(),
            "mixed_hits_vs_on": {
                "reference": "a2_on", "hits": hits, "kept": kept,
                "fraction": kept / hits if hits else None,
                "missed_by_a1": unique, "kept_missed_by_a1": preserved,
                "fraction_missed_by_a1_kept": preserved / unique if unique else None,
            },
        }


@torch.inference_mode()
def evaluate(loader, predict, device, *, reference="b0", detailed=True):
    """Score ordered [N,4,H/2,W/2] boolean masks. Val rows follow sorted source IDs."""
    sources = [name.rsplit("_", 1)[0] for name in loader.dataset.names] if detailed else []
    meters, diagnostics = {}, {}
    offset = 0
    for a, b, y in loader:
        a, b, y = (x.to(device) for x in (a, b, y))
        masks = predict(a, b)
        if detailed:
            target = F.pixel_unshuffle(y[:, None].float(), 2).bool()
            k = target.sum(1, keepdim=True)
            on_hits = target & (k > 0) & (k < 4) & masks["a2_on"]
            unique = on_hits & ~masks["a1"]
            distance = _bands(y.float())
            groups = [(src, len(list(group))) for src, group in groupby(sources[offset:offset + len(y)])]
            offset += len(y)
        else:
            groups = [(None, len(y))]
        for arm, cells in masks.items():
            if arm not in meters:
                meters[arm] = {}
                if detailed:
                    diagnostics[arm] = _Diagnostics(device)
            mask = F.pixel_shuffle(cells.float(), 2)[:, 0]
            start = 0
            for source, size in groups:
                span = slice(start, start + size)
                meters[arm].setdefault(source, ChangeMetrics()).update(mask[span], y[span])
                start += size
            if detailed:
                diagnostics[arm].update(cells, masks[reference], target, k, distance, on_hits, unique)

    metrics, rows = {}, {}
    for arm, by_source in meters.items():
        total = ChangeMetrics()
        total.counts = torch.stack([m.counts for m in by_source.values()]).sum(0)
        metrics[arm] = total.compute()
        if detailed:
            values = [by_source[s].compute() for s in sorted(by_source)]
            rows[arm] = [[row[key] for key in COUNTS] for row in values]
            metrics[arm].update(diagnostics[arm].compute(reference))
    return metrics, rows
