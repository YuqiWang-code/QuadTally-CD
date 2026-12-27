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
    h_total = h_retained = h_range = 0
    for start in range(0, len(target), 16):
        rows = slice(start, start + 16)
        y = target[rows]
        k = _cells(y).sum((2, 4), dtype=torch.int32)
        mixed = (k > 0) & (k < 4)
        n_mixed += mixed.sum().item()
        masks = {name: v[rows] > t for (name, v), t in zip(views.items(), thresholds)}
        for i, mask in enumerate(masks.values()):
            metrics[i].update(mask, y)
            count = _cells(mask).sum((2, 4), dtype=torch.int32)
            errors[i] += ((count - k).abs() * mixed).sum().item()
        old_tp = _cells(y & masks["single"]) & mixed[:, :, None, :, None]
        dual = _cells(masks["asymmetric"])
        retained += (old_tp & dual).sum().item()
        if "a2_reference" in masks:
            # H is fixed by the two single-view models at their own thresholds.
            h = old_tp & ~_cells(masks["a2_reference"])
            h_total += h.sum().item()
            h_retained += (h & dual).sum().item()
            if "range_squared" in masks:
                h_range += (h & _cells(masks["range_squared"])).sum().item()

    results = [meter.compute() for meter in metrics]
    for i, (scores, result) in enumerate(zip(views.values(), results)):
        result["threshold"] = thresholds[i]
        result["mixed_count_mae"] = errors[i] / n_mixed if n_mixed else None
        if result["tp"] != hits:
            # A tied score straddles the requested rank. Keep both attainable
            # operating points, without using the label to split equal scores.
            inclusive = ChangeMetrics()
            for score, y in zip(scores.split(16), target.split(16)):
                inclusive.update(score >= thresholds[i], y)
            result["inclusive"] = inclusive.compute()
    old = results[0]["mixed_tp"]
    report = {
        "target_tp": hits, "exact": all(r["tp"] == hits for r in results),
        **dict(zip(views, results)),
        "mixed_tp_retained": retained, "mixed_tp_retention": retained / old if old else None,
    }
    if "a2_reference" in views:
        h_exact = all(report[name]["tp"] == hits for name in ("a2_reference", "single", "asymmetric"))
        report.update(h_total=h_total, h_retained=h_retained, h_exact=h_exact,
                      h_retention=h_retained / h_total if h_total and h_exact else None)
        if "range_squared" in views:
            exact = all(report[name]["tp"] == hits for name in ("a2_reference", "single", "range_squared"))
            report["range_squared"].update(h_retained=h_range, h_exact=exact,
                                            h_retention=h_range / h_total if h_total and exact else None)
    return report


def compare_views(single, dual, target, control=None, reference_a2=None):
    """Use one strict score threshold per view and target across all val tiles."""
    target = target.bool()
    positives = int(target.numpy().sum())
    if not positives:
        raise ValueError("Recall is undefined without changed pixels on val")
    hits = [positives * pct // 100 for pct in RECALL_PCT]
    views = {"single": single, "asymmetric": dual}
    if control is not None:
        views["range_squared"] = control
    if reference_a2 is not None:
        views["a2_reference"] = reference_a2
    thresholds = [_thresholds(view, target, hits) for view in views.values()]
    return {
        str(pct): _compare(views, target, pair, count)
        for pct, count, pair in zip(RECALL_PCT, hits, zip(*thresholds))
    }


@torch.inference_mode()
def diagnose(checkpoint, data_root, output, device, batch_size=8, reference_a2=None):
    model, ckpt = load_model(checkpoint, device)
    if ckpt["variant"] not in ("a2", "a5", "a5_17"):
        raise ValueError("Expected an A2, A5 or A5-17 checkpoint")
    if output.resolve() in (checkpoint.resolve(), reference_a2 and reference_a2.resolve()):
        raise ValueError("Choose a separate JSON output path")
    reference = None
    if reference_a2:
        reference, ref = load_model(reference_a2, device)
        if ckpt["variant"] != "a5_17" or ref["variant"] != "a2":
            raise ValueError("H requires a calibrated A5-17 and its single-view A2 control")
        for key in ("dataset", "seed", "partition", "normalization", "version", "run", "steps"):
            if ckpt[key] != ref[key]:
                raise ValueError(f"Unpaired A2 control: different {key}")
        if ckpt.get("code_commit") != ref.get("code_commit"):
            raise ValueError("Unpaired A2 control: different training commit")
    data = ChangeDataset(data_root, ckpt["dataset"], "val", normalization=ckpt["normalization"])
    # Reuse the exact same normalized patches for all four predictions.
    offset = 0
    a2_scores = None
    for a, b, y in DataLoader(data, batch_size=batch_size):
        if offset == 0:
            shape = (len(data), *y.shape[-2:])
            single, dual, control = (torch.empty(shape) for _ in range(3))
            labels = torch.empty(shape, dtype=torch.bool)
            if reference is not None:
                a2_scores = torch.empty(shape)
        a, b = a.to(device), b.to(device)
        p, s, diff = model.paired_view_scores(a, b, alpha=ALPHA)
        cells = F.pixel_unshuffle(p, 2)
        spread = cells.amax(1, keepdim=True) - cells.amin(1, keepdim=True)
        shift = 0.5 * (1 - spread).square() * diff
        rows = slice(offset, offset + len(y))
        single[rows], dual[rows], labels[rows] = p[:, 0], s[:, 0], y
        control[rows] = (p + F.interpolate(shift, scale_factor=2, mode="nearest"))[:, 0]
        if reference is not None:
            a2_scores[rows] = reference(a, b)["logits"][:, 0].sigmoid()
        offset += len(y)
    report = {
        "checkpoint": str(checkpoint), "variant": ckpt["variant"], "dataset": data.dataset,
        **{k: ckpt.get(k) for k in ("seed", "version", "run", "step")},
        "training_commit": ckpt.get("code_commit"),
        "calibration": ckpt.get("calibration"),
        "split": "val", "tiles": len(data), "alpha": ALPHA, "range_alpha": 0.5,
        "decision": "score > threshold", "recall_pct": compare_views(single, dual, labels, control, a2_scores),
    }
    if reference_a2:
        report.update(reference_a2=str(reference_a2), a2_step=ref["step"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-a2", type=Path, help="Same-run paired A2 for A5-17 H retention")
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    print(json.dumps(diagnose(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
