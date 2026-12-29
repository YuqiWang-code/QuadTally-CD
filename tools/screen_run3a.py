"""Evaluate both low-weight runs and Run2 endpoints together on a single GPU."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.data import ChangeDataset
from models.experiment import ROOT, check_plan_device, code_commit, run_path, save_json, training_spec
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools.run2a_source_pairs import COUNTS
from tools.run2b_decision import paired_intervals
from tools.run2b_eval import evaluate_paths, measure_paths
from tools.run3a_decision import comparisons, decide
from tools.screen_run2b import PAIR_FIELDS, check_reference as check_on, early_counts, load_phase, read
from tools.summarize import complete_runs

PLAN = ROOT / "docs/experiments/v1_quadtally/Run3-A_plan.json"


def check_reference(plan, outputs, checkpoints):
    archive = read(outputs / plan["version"] / "Run2-B_screen_report.json")
    off = archive["plan"]
    strong = check_on(off, outputs, checkpoints)
    on = strong["plan"]
    if (archive["status"] != "completed" or archive["split"] != "val" or not archive["pairing"]["passed"]
            or archive["step"] != plan["steps"] or archive["reference_plan"] != on
            or plan["reference"] != {"Run2-A": strong["code_commit"], "Run2-B": archive["code_commit"]}):
        raise ValueError("Run3-A requires the paired Run2-A and Run2-B archives")
    if (plan["run"] != "Run3-A" or plan["gpu"] != 0 or plan["seeds"] != [36]
            or plan["variants"] != ["a2", "a5"] or not plan["approved"]):
        raise ValueError("Expected A2-low then A5-low on GPU 0")
    previous = complete_runs(outputs, off)[36]
    for arm in plan["variants"]:
        spec = training_spec(on, arm, on["dataset"], 36)
        spec.update(run=plan["run"], mixed_weight=0.01)
        if training_spec(plan, arm, plan["dataset"], 36) != spec:
            raise ValueError("Unpaired Run3-A training setting")
        if (archive["training"][arm + "_off"] != previous[arm]
                or archive["training"][arm + "_on"] != strong["training"][arm]):
            raise ValueError("Training summaries differ from the archived comparison")
        rel = run_path(off, arm, off["dataset"], 36)
        for file in (checkpoints / rel / "last.pth", outputs / rel / "train_log.csv"):
            if not file.is_file():
                raise FileNotFoundError(file)
    return archive


def references(archive, outputs, checkpoints, device):
    for key, phase in (("on", archive["reference_plan"]), ("off", archive["plan"])):
        revision = archive["code_commit"] if key == "off" else archive["plan"]["reference"]["code_commit"]
        yield key, load_phase(phase, outputs, checkpoints, revision, device)


def pairing(plan, archive, outputs, training, metrics, rows):
    steps = list(range(plan["eval_every"], plan["mixed_after"] + 1, plan["eval_every"]))
    phases = {"on": archive["reference_plan"], "off": archive["plan"], "low": plan}
    early = {}
    for arm in plan["variants"]:
        counts = {key: early_counts(p, arm, outputs, steps) for key, p in phases.items()}
        early[arm] = [{"step": s, **{key: data.get(s) for key, data in counts.items()},
                       "matched": all(s in data and data[s] == counts["on"].get(s) for data in counts.values())}
                      for s in steps]
    expected = {k: v["last_val"] for k, v in training.items()}
    expected.update(archive["metrics"])
    mismatches = {}
    for key, ref in expected.items():
        diff = {k: metrics[key][k] - ref[k] for k in COUNTS if metrics[key][k] != ref[k]}
        if diff:
            mismatches[key] = diff
    source_diff = [k for k, data in archive["source_pairs"]["counts_by_source"].items() if rows[k] != data]
    passed = bool(steps) and not mismatches and not source_diff and all(
        r["matched"] for items in early.values() for r in items)
    return {"passed": passed, "pre_intervention": early, "replay_count_deltas": mismatches,
            "source_count_mismatches": source_diff}


def screen(plan, outputs, checkpoints, data_root, device, *, training_commit=None, screen_gpu=None):
    screen_gpu = plan["gpu"] if screen_gpu is None else screen_gpu
    check_plan_device({**plan, "gpu": screen_gpu}, device)
    revision = code_commit()
    training_commit = training_commit or revision
    archive = check_reference(plan, outputs, checkpoints)
    low = complete_runs(outputs, plan)[36]
    groups = dict(references(archive, outputs, checkpoints, device))
    groups["low"] = load_phase(plan, outputs, checkpoints, training_commit, device)
    models = {}
    training = {**archive["training"], **{key + "_low": row for key, row in low.items()}}
    for level, (loaded, configs) in groups.items():
        for arm, model in loaded.items():
            name = arm if arm in ("a0", "a1") else f"{arm}_{level}"
            models[name] = model
            for field in PAIR_FIELDS + ("initialization",):
                if configs[arm][field] != groups["on"][1][arm][field]:
                    raise ValueError(f"{name} changed {field} across training phases")
    configure_seed(36, True)
    data = ChangeDataset(data_root, plan["dataset"], "val", normalization=groups["on"][1]["a0"]["normalization"])
    sources = Counter(n.rsplit("_", 1)[0] for n in data.names)
    if len(data) != archive["tiles"] or (device.type == "cuda" and
                                        (len(sources) != 64 or set(sources.values()) != {16})):
        raise ValueError("Run3-A validation sources differ from Run2")
    loader = DataLoader(data, batch_size=plan["batch_size"], num_workers=2 if device.type == "cuda" else 0)
    metrics, rows, paths = evaluate_paths(models, loader, device, plan["threshold"])
    matched = pairing(plan, archive, outputs, training, metrics, rows)
    intervals = paired_intervals(rows, comparisons=comparisons, **plan["bootstrap"])
    configure_seed(36, False)
    timing = measure_paths(paths, device, plan["benchmark"])
    decision = decide(metrics, timing, plan["gates"], matched["passed"])
    report = {
        "status": "completed", "code_commit": revision, "plan": plan,
        "training_commit": training_commit, "training_gpu": plan["gpu"],
        "screen_gpu": screen_gpu if device.type == "cuda" else None,
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "split": "val", "step": plan["steps"], "tiles": len(data),
        "training": training, "metrics": metrics, "pairing": matched,
        "source_pairs": {**intervals, "columns": COUNTS, "sources": sorted(sources), "counts_by_source": rows},
        "distance_bands": archive["distance_bands"], "timing": timing, "decision": decision,
    }
    save_json(outputs / plan["version"] / "Run3-A_screen_report.json", report)
    for name, result in metrics.items():
        action = decision["candidates"].get(name, {}).get("action", "control")
        print(f"{name}: F1={result['f1']:.4%} mixed={result['mixed_f1']:.4%} {action}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--outputs", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--checkpoints", type=Path, default=CKPT_ROOT)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--training-commit")
    parser.add_argument("--screen-gpu", type=int)
    parser.add_argument("--check-reference", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan = read(args.plan)
    if args.check_reference:
        archive = check_reference(plan, args.outputs, args.checkpoints)
        for level, (models, _) in references(archive, args.outputs, args.checkpoints, torch.device("cpu")):
            print(level, list(models), "step", archive["step"])
        return
    screen(plan, args.outputs, args.checkpoints, args.data_root, torch.device(args.device),
           training_commit=args.training_commit, screen_gpu=args.screen_gpu)


if __name__ == "__main__":
    main()
