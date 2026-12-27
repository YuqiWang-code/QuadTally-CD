"""Explore Run1 validation errors by source, distance to labels and matched recall."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.build import load_model
from models.data import ChangeDataset
from models.experiment import code_commit, run_path, save_json
from models.model import predict
from models.train import CKPT_ROOT, DEFAULT_PLAN, OUTPUT_ROOT
from tools.diagnose_v1 import RECALL_PCT, _thresholds


def counts(pred, target, cells, bands, source, details):
    def totals(mask):
        per_tile = mask.sum(axis=(1, 2))
        return np.bincount(source, weights=per_tile).astype(np.int64)

    fp = pred & ~target
    fn = ~pred & target
    bg = fp & (cells == 0)
    interior = fn & (cells == 4)
    values = np.stack([totals(pred & target), totals(fp), totals(fn), totals(bg), totals(interior)], axis=1)
    tp, false, missed, pure_fp, pure_fn = (int(v) for v in values.sum(axis=0))
    report = dict(tp=tp, fp=false, fn=missed, pure_bg_fp=pure_fp, pure_change_fn=pure_fn,
                  recall=tp / (tp + missed), precision=tp / (tp + false),
                  f1=2 * tp / (2 * tp + false + missed))
    if details:
        for key, mask in (("pure_bg_fp", bg), ("pure_change_fn", interior)):
            report[key + "_bands"] = np.bincount(bands[mask], minlength=3).tolist()
    return report, values


def paired_interval(groups, draws):
    scores = {}
    for arm, rows in groups.items():
        tp, fp, fn = rows[draws].sum(axis=1).T[:3]
        scores[arm] = 2 * tp / (2 * tp + fp + fn)
    return {arm: np.percentile(100 * (scores["a5"] - scores[arm]), [2.5, 97.5]).tolist()
            for arm in scores if arm != "a5"}


@torch.inference_mode()
def analyze(args):
    torch.set_num_threads(4)
    plan = json.loads(DEFAULT_PLAN.read_text(encoding="utf-8"))
    ds = ChangeDataset(args.data_root, plan["dataset"], "val")
    ids, source = np.unique([s.rsplit("_", 1)[0] for s in ds.names], return_inverse=True)
    draws = np.random.default_rng(36).integers(len(ids), size=(10000, len(ids)))
    report = dict(split="val", sources=len(ids), tiles=len(ds), seed=plan["seed"],
                  evaluation_commit=code_commit(), bootstrap_draws=len(draws), bootstrap_seed=36,
                  bands="Chebyshev distance to opposite label within tile: 1-2, 3-8, >8 or absent")
    for tag in ("best", "last"):
        models, summaries, groups, records = {}, {}, {}, {}
        for arm in plan["variants"]:
            rel = run_path(plan, arm, ds.dataset, plan["seed"])
            summaries[arm] = json.loads((args.outputs / rel / "summary.json").read_text(encoding="utf-8"))
            model, state = load_model(args.checkpoints / rel / f"{tag}.pth", args.device)
            step = summaries[arm]["best_step" if tag == "best" else "step"]
            if (state["step"], state["variant"], state["seed"], state["normalization"]) != (
                    step, arm, plan["seed"], ds.normalization):
                raise ValueError(f"Unpaired checkpoint: {tag} {arm}")
            models[arm] = model
        shape = (len(ds), 256, 256)
        scores = {arm: torch.empty(shape) for arm in models}
        target = torch.empty(shape, dtype=torch.bool)
        bands = torch.empty(shape, dtype=torch.uint8)
        offset = 0
        for a, b, y in DataLoader(ds, batch_size=plan["batch_size"], num_workers=2):
            sl = slice(offset, offset + len(y))
            a, b = a.to(args.device), b.to(args.device)
            target[sl] = y.bool()
            binary = torch.stack([y, 1 - y], dim=1).to(args.device)
            band = (F.max_pool2d(binary, 5, 1, 2).amin(1) == 0).byte()
            band += (F.max_pool2d(binary, 17, 1, 8).amin(1) == 0).byte()
            bands[sl] = band.cpu()
            for arm, model in models.items():
                scores[arm][sl] = predict(model, a, b)["logits"][:, 0].sigmoid().cpu()
            offset += len(y)
        labels = target.numpy()
        k = labels.reshape(len(ds), 128, 2, 128, 2).sum(axis=(2, 4), dtype=np.uint8)
        cells = k.repeat(2, axis=1).repeat(2, axis=2)
        positives = int(labels.sum())
        hits = [positives * pct // 100 for pct in RECALL_PCT]
        for arm, score in scores.items():
            fixed, groups[arm] = counts(score.numpy() > .5, labels, cells, bands.numpy(), source, True)
            ref = summaries[arm][tag + "_val"]
            fixed["delta_vs_training_counts"] = {k: fixed[k] - ref[k] for k in
                                                  ("tp", "fp", "fn", "pure_bg_fp", "pure_change_fn")}
            records[arm] = {"fixed": fixed}
            if tag == "best":
                for pct, cut, n in zip(RECALL_PCT, _thresholds(score, target, hits), hits):
                    point, _ = counts(score.numpy() > cut, labels, cells, bands.numpy(), source, pct == 92)
                    point.update(threshold=cut, target_tp=n, exact=point["tp"] == n)
                    if not point["exact"]:
                        point["inclusive"], _ = counts(score.numpy() >= cut, labels, cells, bands.numpy(),
                                                       source, False)
                    records[arm][str(pct)] = point
        report[tag] = dict(arms=records, source_counts={arm: dict(zip(ids, rows.tolist()))
                                                       for arm, rows in groups.items()},
                           count_columns=["tp", "fp", "fn", "pure_bg_fp", "pure_change_fn"],
                           a5_minus_control_f1_pp_ci95=paired_interval(groups, draws))
    return report


def readout_and_latency(args):
    from tools.benchmark import inference_path, measure
    from models.metrics import ChangeMetrics

    plan = json.loads(DEFAULT_PLAN.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(36)
    ds = ChangeDataset(args.data_root, plan["dataset"], "val")
    report = dict(seed=plan["seed"], evaluation_commit=code_commit(), tiles=len(ds), split="val")
    for tag in ("last", "best"):
        arms = plan["variants"] if tag == "last" else ["a2", "a5"]
        models = {}
        for arm in arms:
            rel = run_path(plan, arm, ds.dataset, plan["seed"])
            models[arm], _ = load_model(args.checkpoints / rel / f"{tag}.pth", device)
        if tag == "last":
            paths = [inference_path(models[arm], "single", 256, None) for arm in arms]
            report["timing_last"] = dict(zip(arms, measure(paths, "single", device, 256, 50, 300)))
            del paths
        scores = {arm: ChangeMetrics() for arm in ("a2", "a5", "a5_beta_off")}
        errors = {arm: torch.zeros(3, dtype=torch.float64, device=device) for arm in scores}
        cells = mixed_cells = 0
        switches = torch.zeros(5, 2, dtype=torch.int64, device=device)
        for a, b, y in DataLoader(ds, batch_size=8, num_workers=2):
            a, b, y = a.to(device), b.to(device), y.to(device)
            truth = F.pixel_unshuffle(y[:, None], 2).bool()
            k = truth.sum(1)
            mixed = (k > 0) & (k < 4)
            cells += k.numel()
            mixed_cells += mixed.sum()
            independent = models["a2"](a, b)
            joint = models["a5"](a, b)
            before, after = joint["u"].sigmoid() > .5, joint["z"].sigmoid() > .5
            for level in range(5):
                region = (k == level)[:, None]
                switches[level, 0] += (region & (before != truth) & (after == truth)).sum()
                switches[level, 1] += (region & (before == truth) & (after != truth)).sum()
            _, off_logq = models["a5"].readout(joint["u"])
            views = {"a2": (independent["z"], independent["logq"]),
                     "a5": (joint["z"], joint["logq"]), "a5_beta_off": (joint["u"], off_logq)}
            for name, (z, logq) in views.items():
                pred = z.sigmoid() > .5
                scores[name].update(F.pixel_shuffle(pred.float(), 2)[:, 0].bool(), y)
                nll = -logq.gather(1, k[:, None])[:, 0]
                errors[name] += torch.stack([nll.sum(dtype=torch.float64), (nll * mixed).sum(dtype=torch.float64),
                                             ((pred.sum(1) - k).abs() * mixed).sum()])
        report[tag] = dict(cells=cells, mixed_cells=int(mixed_cells), beta_on_corrected_and_broken_by_k=switches.tolist())
        for name, metric in scores.items():
            all_nll, mixed_nll, mixed_error = errors[name].tolist()
            report[tag][name] = dict(**metric.compute(), nll=all_nll / cells, mixed_nll=mixed_nll / int(mixed_cells),
                                     mixed_count_mae=mixed_error / int(mixed_cells))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=CKPT_ROOT)
    parser.add_argument("--outputs", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--readout", action="store_true", help="Time all arms and isolate the A5 count bias")
    args = parser.parse_args()
    if args.readout:
        with torch.inference_mode():
            result = readout_and_latency(args)
        dest = args.outputs / "v1_quadtally/Run1_readout_timing.json"
        save_json(dest, result)
        print(dest)
        for arm, row in result["timing_last"].items():
            print(arm, row["p50_ms"], row["p95_ms"])
        for tag in ("best", "last"):
            print(tag, result[tag]["beta_on_corrected_and_broken_by_k"])
        raise SystemExit
    result = analyze(args)
    dest = args.outputs / "v1_quadtally/Run1_val_diagnostics.json"
    save_json(dest, result)
    print(dest)
    for tag in ("best", "last"):
        print(tag, result[tag]["a5_minus_control_f1_pp_ci95"])
        for name, points in result[tag]["arms"].items():
            print(name, "delta", points["fixed"]["delta_vs_training_counts"],
                  [(pct, round(points[pct]["f1"] * 100, 5), points[pct]["exact"])
                   for pct in ("90", "92", "94") if pct in points])
