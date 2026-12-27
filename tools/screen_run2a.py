"""Fit on held-out training sources and screen the seven Run2-A readouts."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.build import load_model
from models.data import ChangeDataset
from models.experiment import ROOT, check_plan_device, code_commit, run_path, save_json, training_spec
from models.metrics import ChangeMetrics
from models.model import TRAIN_VARIANTS, predict
from models.resume import save_weights
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools.benchmark import inference_path, measure
from tools.run2a_decision import ARMS, CANDIDATES, decide
from tools.run2a_readouts import fit_readouts, load_readouts
from tools.summarize import complete_runs

PLAN = ROOT / "docs/experiments/v1_quadtally/Run2-A_plan.json"


def load_training(plan, outputs, checkpoints, revision, device):
    if (plan["run"] != "Run2-A" or plan["partition"] != "source80" or plan["dataset"] != "LEVIR-CD-256"
            or len(plan["seeds"]) != 1 or tuple(plan["variants"]) != TRAIN_VARIANTS
            or plan["threshold"] != 0.5 or plan["gpu"] != 1):
        raise ValueError("Expected the single-seed Run2-A plan on physical GPU 1")
    seed = plan["seeds"][0]
    rows = complete_runs(outputs, plan)[seed]
    models, normalization = {}, None
    for arm in TRAIN_VARIANTS:
        directory = run_path(plan, arm, plan["dataset"], seed)
        path = checkpoints / directory / "last.pth"
        models[arm], checkpoint = load_model(path, device)
        expected = {**training_spec(plan, arm, plan["dataset"], seed),
                    "code_commit": revision, "step": plan["steps"], "device": device.type}
        if device.type == "cuda":
            expected["physical_gpu"] = plan["gpu"]
        if rows[arm]["code_commit"] != revision or any(checkpoint.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Use the matching training revision and final checkpoint: {path}")
        if normalization is None:
            normalization = checkpoint["normalization"]
        elif normalization != checkpoint["normalization"]:
            raise ValueError(f"Different normalization: {path}")
        del checkpoint
    return models, normalization, rows


def freeze_readouts(model, plan, revision, destination, data_root, normalization, device):
    """Persist the dev choices before validation, including across a screen restart."""
    identity = {"plan": plan, "code_commit": revision, "source": "a5/last.pth"}
    if destination.exists():
        record = torch.load(destination, map_location="cpu", weights_only=True)
        if any(record[k] != v for k, v in identity.items()):
            raise ValueError("Frozen readouts belong to a different Run2-A plan")
        meta = record["metadata"]
        readouts = load_readouts(model, meta)
    else:
        readouts, meta = fit_readouts(model, data_root, normalization, plan["readouts"],
                                      device, plan["batch_size"])
        save_weights(destination, {**identity, "metadata": meta})
    return readouts, {k: v for k, v in meta.items() if k != "gate_weights"}


@torch.inference_mode()
def validate(models, loader, device, threshold):
    meters = {arm: ChangeMetrics() for arm in ARMS}
    # Each K bin contains errors, corrected and newly broken pixels vs position-only.
    bins = {arm: torch.zeros(5, 3, dtype=torch.int64, device=device) for arm in ARMS}
    bands = {arm: torch.zeros(2, 3, dtype=torch.int64, device=device) for arm in ARMS}
    count_error = {arm: torch.zeros((), dtype=torch.int64, device=device) for arm in ARMS}
    mixed_cells = torch.zeros((), dtype=torch.int64, device=device)
    for a, b, y in loader:
        a, b, y = (x.to(device) for x in (a, b, y))
        target = F.pixel_unshuffle(y[:, None], 2).bool()
        k = target.sum(1)
        mixed = (k > 0) & (k < 4)
        mixed_cells += mixed.sum()
        pair = torch.stack([y, 1 - y], dim=1)
        distance = (F.max_pool2d(pair, 5, 1, 2).amin(1) == 0).float()
        distance += (F.max_pool2d(pair, 17, 1, 8).amin(1) == 0).float()
        distance = F.pixel_unshuffle(distance[:, None], 2)
        wrong = {}
        for arm in ARMS:
            pred = predict(models[arm], a, b)["logits"].sigmoid() > threshold
            meters[arm].update(pred[:, 0], y)
            cells = F.pixel_unshuffle(pred.float(), 2).bool()
            wrong[arm] = cells != target
            count_error[arm] += ((cells.sum(1) - k).abs() * mixed).sum()
        base = wrong["a5_beta0"]
        for arm, errors in wrong.items():
            for level in range(5):
                region = (k == level)[:, None]
                bins[arm][level] += torch.stack(((region & errors).sum(),
                                                 (region & base & ~errors).sum(),
                                                 (region & ~base & errors).sum()))
            for band in range(3):
                area = errors & (distance == band)
                bands[arm][0, band] += (area & (k == 0)[:, None]).sum()
                bands[arm][1, band] += (area & (k == 4)[:, None]).sum()
    n = int(mixed_cells)
    scores = {}
    for arm in ARMS:
        by_k = [{"k": i, "errors": total, "corrected": gained, "broken": lost,
                 "net_corrected": gained - lost}
                for i, (total, gained, lost) in enumerate(bins[arm].tolist())]
        scores[arm] = {**meters[arm].compute(), "mixed_cells": n,
                       "mixed_count_mae": int(count_error[arm]) / n if n else None,
                       "by_k_vs_beta0": by_k, "pure_bg_fp_bands": bands[arm][0].tolist(),
                       "pure_change_fn_bands": bands[arm][1].tolist()}
    return scores


def screen(plan, outputs, checkpoints, data_root, device):
    check_plan_device(plan, device)
    revision = code_commit()
    models, stats, rows = load_training(plan, outputs, checkpoints, revision, device)
    seed = plan["seeds"][0]
    configure_seed(seed, True)
    snapshot = checkpoints / run_path(plan, "a5", plan["dataset"], seed) / "readouts.pth"
    print("Selecting readouts on fit/dev", flush=True)
    extra, selection = freeze_readouts(models["a5"], plan, revision, snapshot, data_root, stats, device)
    models.update(extra)
    for model in models.values():
        model.to(device).eval()
    print("Locked readouts:", {k: selection[k]["strength"] for k in ("a5_lambda", "a5_gate")}, flush=True)
    validation = ChangeDataset(data_root, plan["dataset"], "val", normalization=stats)
    loader = DataLoader(validation, batch_size=plan["batch_size"], num_workers=2 if device.type == "cuda" else 0)
    metrics = validate(models, loader, device, plan["threshold"])
    for arm in TRAIN_VARIANTS:
        if any(metrics[arm][k] != rows[arm]["last_val"][k] for k in ("tp", "fp", "fn", "tn")):
            raise ValueError(f"{arm} validation differs from its final training record")
    print("Timing all seven readouts", flush=True)
    # Time the ordinary inference path after the deterministic training replay.
    configure_seed(seed, False)
    timing_plan = plan["benchmark"]
    paths = [inference_path(models[arm], "single", timing_plan["size"], None) for arm in ARMS]
    timing = dict(zip(ARMS, measure(paths, "single", device, **timing_plan)))
    decision = decide(metrics, timing, plan["gates"])
    report = {"status": "completed", "plan": plan, "code_commit": revision,
              "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "split": "val", "tiles": len(validation), "step": plan["steps"],
              "selection": selection, "training": rows, "metrics": metrics,
              "distance_bands": ["1-2", "3-8", ">8 or absent within tile"],
              "timing": timing, "decision": decision}
    save_json(outputs / plan["version"] / "Run2-A_screen_report.json", report)
    for arm in ARMS:
        action = decision["candidates"][arm]["action"] if arm in CANDIDATES else "control"
        print(f"{arm}: F1={metrics[arm]['f1']:.4%} P50={timing[arm]['p50_ms']:.3f}ms {action}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--outputs", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--checkpoints", type=Path, default=CKPT_ROOT)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    screen(json.loads(args.plan.read_text(encoding="utf-8")), args.outputs, args.checkpoints,
           args.data_root, torch.device(args.device))
