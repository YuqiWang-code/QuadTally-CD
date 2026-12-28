"""Pair the Run2-B loss ablation with Run2-A and evaluate all paths on GPU 0."""

import argparse
import csv
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.build import load_model
from models.data import ChangeDataset
from models.experiment import ROOT, check_plan_device, code_commit, run_path, save_json, training_spec
from models.model import TRAIN_VARIANTS
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools.run2a_source_pairs import COUNTS
from tools.run2b_decision import decide, paired_intervals
from tools.run2b_eval import evaluate_paths, measure_paths
from tools.summarize import complete_runs

PLAN = ROOT / "docs/experiments/v1_quadtally/Run2-B_plan.json"
PAIR_FIELDS = ("pretrained", "normalization", "workers", "training_pairs", "validation_pairs", "device")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_reference(plan, outputs, checkpoints):
    """Validate the on-arm archive before spending the off-arm training budget."""
    ref = plan["reference"]
    report = read(outputs / plan["version"] / "Run2-A_screen_report.json")
    on = report["plan"]
    if (plan["run"] != "Run2-B" or plan["variants"] != ["a2", "a5"] or plan["gpu"] != 0
            or plan["mixed_after"] != plan["steps"] or plan["seeds"] != [36]
            or not all(plan[k] for k in ("approved", "paired_init", "deterministic"))):
        raise ValueError("Run2-B must train A2-off and A5-off on physical GPU 0")
    if (report["status"] != "completed" or report["split"] != "val"
            or report["code_commit"] != ref["code_commit"] or report["step"] != plan["steps"]
            or on["run"] != ref["run"] or on["run"] != "Run2-A" or tuple(on["variants"]) != TRAIN_VARIANTS
            or on["mixed_after"] != ref["mixed_after"] or on["gpu"] != ref["gpu"]
            or on["seeds"] != plan["seeds"] or on["threshold"] != 0.5):
        raise ValueError("Run2-A reference does not match the approved screen")
    seed = plan["seeds"][0]
    for arm in plan["variants"]:
        expected = training_spec(on, arm, on["dataset"], seed)
        expected.update(run=plan["run"], mixed_after=plan["steps"])
        if training_spec(plan, arm, plan["dataset"], seed) != expected:
            raise ValueError("Run2-B changed a paired setting beyond the mixed loss schedule")
    if complete_runs(outputs, on)[seed] != report["training"]:
        raise ValueError("Run2-A training summaries differ from the reference screen")
    for arm in on["variants"]:
        rel = run_path(on, arm, on["dataset"], seed)
        if not (checkpoints / rel / "last.pth").is_file():
            raise FileNotFoundError(checkpoints / rel / "last.pth")
        if arm in plan["variants"] and not (outputs / rel / "train_log.csv").is_file():
            raise FileNotFoundError(outputs / rel / "train_log.csv")
    return report


def load_phase(plan, outputs, checkpoints, revision, device):
    seed = plan["seeds"][0]
    models, configs = {}, {}
    for arm in plan["variants"]:
        rel = run_path(plan, arm, plan["dataset"], seed)
        config = read(outputs / rel / "config.json")
        path = checkpoints / rel / "last.pth"
        model, checkpoint = load_model(path, device)
        expected = {**training_spec(plan, arm, plan["dataset"], seed), "code_commit": revision}
        if config["device"] == "cuda" or device.type == "cuda":
            expected["device"] = "cuda"
            expected["physical_gpu"] = plan["gpu"]
        if (checkpoint["step"] != plan["steps"] or any(config[k] != v for k, v in expected.items())
                or any(checkpoint.get(k) != v for k, v in config.items())):
            raise ValueError(f"Wrong training version, configuration or checkpoint: {path}")
        models[arm], configs[arm] = model, config
    return models, configs


def early_counts(plan, arm, outputs, steps):
    rel = run_path(plan, arm, plan["dataset"], plan["seeds"][0])
    with (outputs / rel / "train_log.csv").open(encoding="utf-8", newline="") as stream:
        return {int(r["step"]): {k: int(r[k]) for k in COUNTS}
                for r in csv.DictReader(stream) if int(r["step"]) in steps}


def check_pairing(on, off, outputs, archive, metrics, training):
    """Keep observed differences when the pre-intervention or replay checks fail."""
    steps = list(range(on["eval_every"], on["mixed_after"] + 1, on["eval_every"]))
    if not steps:
        raise ValueError("No pre-intervention validations available")
    early, mismatches = {}, {}
    for arm in off["variants"]:
        before = early_counts(on, arm, outputs, steps)
        after = early_counts(off, arm, outputs, steps)
        early[arm] = [{"step": step, "on": before.get(step), "off": after.get(step),
                       "matched": step in before and before[step] == after.get(step)} for step in steps]
    expected = {key: row["last_val"] for key, row in training.items()}
    for arm in ("a0", "a1", "a2", "a5", "a5_beta0"):
        name = arm if arm in ("a0", "a1") else arm + "_on"
        expected[name] = archive["metrics"][arm]
    for name, old in expected.items():
        diff = {k: metrics[name][k] - old[k] for k in COUNTS if metrics[name][k] != old[k]}
        if diff:
            mismatches[name] = diff
    ok = all(item["matched"] for items in early.values() for item in items) and not mismatches
    return {"passed": ok, "pre_intervention": early, "replay_count_deltas": mismatches}


def screen(plan, outputs, checkpoints, data_root, device):
    check_plan_device(plan, device)
    revision = code_commit()
    archive = check_reference(plan, outputs, checkpoints)
    on = archive["plan"]
    seed = plan["seeds"][0]
    off_rows = complete_runs(outputs, plan)[seed]
    on_models, on_config = load_phase(on, outputs, checkpoints, archive["code_commit"], device)
    off_models, off_config = load_phase(plan, outputs, checkpoints, revision, device)
    for arm in plan["variants"]:
        for k in PAIR_FIELDS + ("initialization",):
            if on_config[arm][k] != off_config[arm][k]:
                raise ValueError(f"{arm} changed {k} across training phases")
    models, training = {}, {}
    for suffix, group, rows in (("on", on_models, archive["training"]), ("off", off_models, off_rows)):
        for arm, model in group.items():
            key = arm if arm in ("a0", "a1") else f"{arm}_{suffix}"
            models[key], training[key] = model, rows[arm]

    configure_seed(seed, True)
    data = ChangeDataset(data_root, plan["dataset"], "val", normalization=on_config["a0"]["normalization"])
    sources = Counter(name.rsplit("_", 1)[0] for name in data.names)
    if len(data) != archive["tiles"] or (device.type == "cuda" and
                                        (len(sources) != 64 or set(sources.values()) != {16})):
        raise ValueError("Run2-B validation sources differ from Run2-A")
    loader = DataLoader(data, batch_size=plan["batch_size"], num_workers=2 if device.type == "cuda" else 0)
    metrics, rows, paths = evaluate_paths(models, loader, device, plan["threshold"])
    pairing = check_pairing(on, plan, outputs, archive, metrics, training)
    intervals = paired_intervals(rows, **plan["bootstrap"])
    configure_seed(seed, False)
    timing = measure_paths(paths, device, plan["benchmark"])
    decision = decide(metrics, timing, plan["gates"], pairing["passed"])
    report = {
        "status": "completed", "code_commit": revision, "plan": plan, "reference_plan": on,
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "split": "val", "step": plan["steps"], "tiles": len(data), "training": training,
        "pairing": pairing, "metrics": metrics, "distance_bands": archive["distance_bands"],
        "source_pairs": {**intervals, "columns": COUNTS, "counts_by_source": rows},
        "timing": timing, "decision": decision,
    }
    save_json(outputs / plan["version"] / "Run2-B_screen_report.json", report)
    print("Paired comparison:", "valid" if pairing["passed"] else "investigate_pairing")
    for name, result in metrics.items():
        action = decision["candidates"].get(name, {}).get("action", "control")
        print(f"{name}: F1={result['f1']:.4%} P50={timing[name]['p50_ms']:.3f}ms {action}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--outputs", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--checkpoints", type=Path, default=CKPT_ROOT)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check-reference", action="store_true", help="Inspect the archived on arms on CPU")
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan = read(args.plan)
    if args.check_reference:
        archive = check_reference(plan, args.outputs, args.checkpoints)
        load_phase(archive["plan"], args.outputs, args.checkpoints, archive["code_commit"], torch.device("cpu"))
        for arm, row in archive["training"].items():
            print(arm, row["step"], row["code_commit"])
        return
    screen(plan, args.outputs, args.checkpoints, args.data_root, torch.device(args.device))


if __name__ == "__main__":
    main()
