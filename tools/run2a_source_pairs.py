"""Exploratory paired bootstrap of frozen Run2-A predictions by LEVIR source."""

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.data import ChangeDataset
from models.experiment import check_plan_device, save_json
from models.innovations.run2a import FrozenReadout
from models.metrics import ChangeMetrics
from models.model import predict
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools.screen_run2a import load_training

COUNTS = ("tp", "fp", "fn", "mixed_tp", "mixed_fp", "mixed_fn", "pure_bg_fp", "pure_change_fn")
PAIRS = (("a1", "a0"), ("a2", "a1"), ("a5", "a2"), ("a5", "a5_beta0"),
         ("a5_beta0", "a1"), ("a5_beta0", "a2"))


@torch.inference_mode()
def source_counts(report):
    plan = report["plan"]
    device = torch.device("cuda")
    check_plan_device(plan, device)
    models, normalization, _ = load_training(plan, OUTPUT_ROOT, CKPT_ROOT, report["code_commit"], device)
    configure_seed(plan["seeds"][0], True)
    models["a5_beta0"] = FrozenReadout(models["a5"], 0)
    data = ChangeDataset(Path("/share_datasets/CD"), plan["dataset"], "val", normalization=normalization)
    sources = [name.rsplit("_", 1)[0] for name in data.names]
    sizes = Counter(sources)
    if len(sizes) != 64 or set(sizes.values()) != {16}:
        raise ValueError("Expected 64 validation sources with 16 tiles each")
    meters = {key: {source: ChangeMetrics() for source in sizes} for key in models}
    loader = DataLoader(data, batch_size=plan["batch_size"], num_workers=2)
    offset = 0
    for a, b, target in loader:
        a, b, target = (x.to(device) for x in (a, b, target))
        names = sources[offset:offset + len(a)]
        offset += len(a)
        for key, model in models.items():
            mask = predict(model, a, b)["logits"][:, 0].sigmoid() > plan["threshold"]
            for i, source in enumerate(names):
                meters[key][source].update(mask[i:i + 1], target[i:i + 1])
    rows = {}
    for key, by_source in meters.items():
        values = [by_source[source].compute() for source in sorted(sizes)]
        rows[key] = [[row[k] for k in COUNTS] for row in values]
        if np.sum(rows[key], axis=0).tolist() != [report["metrics"][key][k] for k in COUNTS]:
            raise ValueError(f"{key} source totals disagree with the frozen screen")
    return rows


def paired_intervals(rows, seed=36, draws=10000):
    """Draw the same source multiplicities for each arm and recompute pooled F1."""
    n = len(rows["a1"])
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    weights = np.vstack((np.ones(n, dtype=np.int64), weights))
    stats = {}
    for key, counts in rows.items():
        tp, fp, fn, mtp, mfp, mfn, bg, change = (weights @ np.asarray(counts)).T
        stats[key] = {
            "f1_pp": 200 * tp / (2 * tp + fp + fn),
            "mixed_f1_pp": 200 * mtp / (2 * mtp + mfp + mfn),
            "pure_bg_fp": bg, "pure_change_fn": change,
        }
    contrasts = {}
    for a, b in PAIRS:
        result = {}
        for metric, values in stats[a].items():
            diff = values - stats[b][metric]
            result[metric] = {"delta": diff[0].item(),
                              "percentile_95": np.quantile(diff[1:], [.025, .975]).tolist()}
        contrasts[f"{a}_minus_{b}"] = result
    return {"draws": draws, "seed": seed, "n_sources": n, "contrasts": contrasts}


def main():
    root = OUTPUT_ROOT / "v1_quadtally"
    screen = root / "Run2-A_screen_report.json"
    output = root / "Run2-A_source_pairs.json"
    if os.environ.get("DRY_RUN") == "1":
        print(f"{screen} -> {output} (GPU 1, val, last, paired by source)")
        return
    report = json.loads(screen.read_text(encoding="utf-8"))
    if report["status"] != "completed" or report["split"] != "val" or report["step"] != 49500:
        raise ValueError("Expected the completed Run2-A last-step validation screen")
    torch.set_num_threads(4)
    rows = source_counts(report)
    result = {"scope": "exploratory_validation", "training_commit": report["code_commit"],
              "step": report["step"], "threshold": report["plan"]["threshold"],
              **paired_intervals(rows), "columns": COUNTS, "counts_by_source": rows}
    save_json(output, result)
    print(output)


if __name__ == "__main__":
    main()
