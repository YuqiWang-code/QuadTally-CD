"""Compare single and corrected dual views at global validation recall targets."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.build import load_model
from models.data import ChangeDataset
from models.metrics import ChangeMetrics


RECALL_PCT = (90, 92, 94)
ALPHA = 0.4


def _thresholds(scores, target, hits):
    # The (T+1)-th highest positive is at ascending index N-T-1.
    positive = scores.numpy()[target.numpy()]
    indices = [positive.size - t - 1 for t in hits]
    positive.partition(indices)
    return positive[indices].tolist()


def _cells(x):
    n, h, w = x.shape
    return x.reshape(n, h // 2, 2, w // 2, 2)


def _compare(views, target, thresholds, hits):
    metrics = [ChangeMetrics() for _ in views]
    errors = [0] * len(views)
    n_mixed = retained = 0
    for start in range(0, len(target), 16):
        rows = slice(start, start + 16)
        y = target[rows]
        k = _cells(y).sum((2, 4), dtype=torch.int32)
        mixed = (k > 0) & (k < 4)
        n_mixed += mixed.sum().item()
        masks = [v[rows] > t for v, t in zip(views, thresholds)]
        for i, mask in enumerate(masks):
            metrics[i].update(mask, y)
            count = _cells(mask).sum((2, 4), dtype=torch.int32)
            errors[i] += ((count - k).abs() * mixed).sum().item()
        both = _cells(y & masks[0] & masks[1])
        retained += (both & mixed[:, :, None, :, None]).sum().item()

    results = [meter.compute() for meter in metrics]
    for i, result in enumerate(results):
        result["threshold"] = thresholds[i]
        result["mixed_count_mae"] = errors[i] / n_mixed if n_mixed else None
        if result["tp"] != hits:
            # A tied score straddles the requested rank. Keep both attainable
            # operating points, without using the label to split equal scores.
            inclusive = ChangeMetrics()
            for score, y in zip(views[i].split(16), target.split(16)):
                inclusive.update(score >= thresholds[i], y)
            result["inclusive"] = inclusive.compute()
    old = results[0]["mixed_tp"]
    return {
        "target_tp": hits, "exact": all(r["tp"] == hits for r in results),
        **dict(zip(("single", "asymmetric", "range_squared"), results)),
        "mixed_tp_retained": retained, "mixed_tp_retention": retained / old if old else None,
    }


def compare_views(single, dual, target, control=None):
    """Use one strict score threshold per view and target across all val tiles."""
    target = target.bool()
    positives = int(target.numpy().sum())
    if not positives:
        raise ValueError("Recall is undefined without changed pixels on val")
    hits = [positives * pct // 100 for pct in RECALL_PCT]
    views = (single, dual) if control is None else (single, dual, control)
    thresholds = [_thresholds(view, target, hits) for view in views]
    return {
        str(pct): _compare(views, target, pair, count)
        for pct, count, pair in zip(RECALL_PCT, hits, zip(*thresholds))
    }


@torch.inference_mode()
def diagnose(checkpoint, data_root, output, device, batch_size=8):
    model, ckpt = load_model(checkpoint, device)
    if ckpt["variant"] not in ("a2", "a5", "a5_17"):
        raise ValueError("Expected an A2, A5 or A5-17 checkpoint")
    if output.resolve() == checkpoint.resolve():
        raise ValueError("Choose a separate JSON output path")
    data = ChangeDataset(data_root, ckpt["dataset"], "val", normalization=ckpt["normalization"])
    # At 1024 × 256², three FP32 scores and a Boolean label occupy 832 MiB on CPU.
    offset = 0
    for a, b, y in DataLoader(data, batch_size=batch_size):
        if offset == 0:
            shape = (len(data), *y.shape[-2:])
            single, dual, control = (torch.empty(shape) for _ in range(3))
            labels = torch.empty(shape, dtype=torch.bool)
        p, s, diff = model.paired_view_scores(a.to(device), b.to(device), alpha=ALPHA)
        cells = F.pixel_unshuffle(p, 2)
        spread = cells.amax(1, keepdim=True) - cells.amin(1, keepdim=True)
        shift = 0.5 * (1 - spread).square() * diff
        rows = slice(offset, offset + len(y))
        single[rows], dual[rows], labels[rows] = p[:, 0], s[:, 0], y
        control[rows] = (p + F.interpolate(shift, scale_factor=2, mode="nearest"))[:, 0]
        offset += len(y)
    report = {
        "checkpoint": str(checkpoint), "variant": ckpt["variant"], "dataset": data.dataset,
        "split": "val", "tiles": len(data), "alpha": ALPHA, "range_alpha": 0.5,
        "decision": "score > threshold", "recall_pct": compare_views(single, dual, labels, control),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    print(json.dumps(diagnose(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
