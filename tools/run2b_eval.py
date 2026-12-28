"""Run2-B validation, within-condition readout comparisons and inference timing."""

import torch
from torch.nn import functional as F

from models.innovations.run2a import FrozenReadout
from models.metrics import ChangeMetrics
from models.model import predict
from tools.benchmark import inference_path, measure
from tools.run2a_source_pairs import COUNTS


def _paths(models):
    paths = {"a0": models["a0"], "a1": models["a1"]}
    for condition in ("on", "off"):
        a2, a5 = f"a2_{condition}", f"a5_{condition}"
        paths[a2] = FrozenReadout(models[a2], 0)
        paths[a5] = models[a5]
        paths[f"a5_beta0_{condition}"] = FrozenReadout(models[a5], 0)
    return paths


def _checked_logits(models, paths, a, b):
    logits = {arm: predict(paths[arm], a, b)["logits"] for arm in ("a0", "a1")}
    for condition in ("on", "off"):
        a2, a5 = f"a2_{condition}", f"a5_{condition}"
        joint = predict(models[a5], a, b)
        logits[a5] = joint["logits"]
        # The position-only path must preserve each logit before thresholding.
        for arm, reference in ((a2, predict(models[a2], a, b)["logits"]),
                               (f"a5_beta0_{condition}", F.pixel_shuffle(joint["u"], 2))):
            logits[arm] = predict(paths[arm], a, b)["logits"]
            if not torch.equal(logits[arm], reference):
                raise ValueError(f"{arm} position logits differ from the trained model")
    return logits


@torch.inference_mode()
def evaluate_paths(models, loader, device, threshold):
    """Evaluate in dataset order so each arm has the same sorted LEVIR source rows."""
    paths = _paths(models)
    sources = [name.rsplit("_", 1)[0] for name in loader.dataset.names]
    source_ids = sorted(set(sources))
    meters = {arm: {s: ChangeMetrics() for s in source_ids} for arm in paths}
    bins = {arm: torch.zeros(5, 3, dtype=torch.int64, device=device) for arm in paths}
    bands = {arm: torch.zeros(2, 3, dtype=torch.int64, device=device) for arm in paths}
    count_error = {arm: torch.zeros((), dtype=torch.int64, device=device) for arm in paths}
    mixed_cells = torch.zeros((), dtype=torch.int64, device=device)
    offset = 0
    for a, b, y in loader:
        a, b, y = (x.to(device) for x in (a, b, y))
        names = sources[offset:offset + len(y)]
        offset += len(y)
        target = F.pixel_unshuffle(y[:, None], 2).bool()
        k = target.sum(1, keepdim=True)
        mixed = (k > 0) & (k < 4)
        mixed_cells += mixed.sum()
        pair = torch.stack([y, 1 - y], dim=1)
        distance = (F.max_pool2d(pair, 5, 1, 2).amin(1) == 0).float()
        distance += (F.max_pool2d(pair, 17, 1, 8).amin(1) == 0).float()
        distance = F.pixel_unshuffle(distance[:, None], 2)
        wrong = {}
        for arm, logits in _checked_logits(models, paths, a, b).items():
            mask = logits.sigmoid() > threshold
            for i, source in enumerate(names):
                meters[arm][source].update(mask[i:i + 1, 0], y[i:i + 1])
            cells = F.pixel_unshuffle(mask.float(), 2).bool()
            wrong[arm] = cells != target
            count_error[arm] += ((cells.sum(1, keepdim=True) - k).abs() * mixed).sum()
        for arm, errors in wrong.items():
            base = wrong["a5_beta0_off" if arm.endswith("_off") else "a5_beta0_on"]
            for level in range(5):
                region = k == level
                bins[arm][level] += torch.stack(((region & errors).sum(),
                                                 (region & base & ~errors).sum(),
                                                 (region & ~base & errors).sum()))
            for band in range(3):
                area = errors & (distance == band)
                bands[arm][0, band] += (area & (k == 0)).sum()
                bands[arm][1, band] += (area & (k == 4)).sum()

    n = int(mixed_cells)
    metrics, rows = {}, {}
    for arm, by_source in meters.items():
        total = ChangeMetrics()
        total.counts = torch.stack([m.counts for m in by_source.values()]).sum(0)
        values = [m.compute() for m in by_source.values()]
        rows[arm] = [[v[key] for key in COUNTS] for v in values]
        by_k = [{"k": i, "errors": errors, "corrected": gained, "broken": lost,
                 "net_corrected": gained - lost}
                for i, (errors, gained, lost) in enumerate(bins[arm].tolist())]
        metrics[arm] = {**total.compute(), "mixed_cells": n,
                        "mixed_count_mae": int(count_error[arm]) / n if n else None,
                        "by_k_vs_beta0": by_k, "pure_bg_fp_bands": bands[arm][0].tolist(),
                        "pure_change_fn_bands": bands[arm][1].tolist()}
    return metrics, rows, paths


def measure_paths(paths, device, benchmark):
    """Time the validated paths together on the same resident input pair."""
    forwards = [inference_path(model, "single", benchmark["size"], None) for model in paths.values()]
    return dict(zip(paths, measure(forwards, "single", device, **benchmark)))
