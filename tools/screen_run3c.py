"""Pair A2-mid and A2-low with both count decisions on LEVIR validation sources."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.data import ChangeDataset
from models.experiment import ROOT, check_plan_device, code_commit, run_path, save_json, training_spec
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools.queue_run import gpu_usage, now
from tools.run2a_source_pairs import COUNTS
from tools.run3c_decision import BOOTSTRAP, GATES, decide, summarize_pairs
from tools.run3c_eval import evaluate_paths, timing_paths
from tools.screen_run2b import PAIR_FIELDS, early_counts, load_phase, read
from tools.screen_run3b import load_frozen, sources
from tools.summarize import complete_runs

PLAN = ROOT / "docs/experiments/v1_quadtally/Run3-C_plan.json"
REPLAY = {"a0": "a0", "a1": "a1", "a2_off": "a2_off", "a2_on": "a2_on",
          "a5_beta0_on": "a5_beta0_on", "low_b0": "b0", "low_b1": "b1"}


def check_reference(plan, outputs, checkpoints, device=torch.device("cpu")):
    """Check the historical training settings and both locked readouts before training."""
    prior = read(outputs / plan["version"] / "Run3-B_screen_report.json")
    if (prior["status"] != "completed" or prior["split"] != "val" or not prior["pairing"]["passed"]
            or prior["step"] != plan["steps"]
            or plan["reference"] != {**prior["plan"]["reference"], "Run3-B": prior["code_commit"]}):
        raise ValueError("Run3-C requires the paired Run3-B report")
    if (plan["run"] != "Run3-C" or not plan["approved"] or plan["gpu"] != 1 or plan["seeds"] != [36]
            or plan["variants"] != ["a2"] or plan["gates"] != GATES or plan["bootstrap"] != BOOTSTRAP
            or (plan["primary"], plan["secondary"]) != ("mid_b0", "mid_b1")):
        raise ValueError("Expected the single A2-mid plan on physical GPU 1")
    archive, models, normalization = load_frozen(prior["plan"], outputs, checkpoints, device)
    low = archive["plan"]
    expected = training_spec(low, "a2", low["dataset"], 36)
    expected.update(run="Run3-C", mixed_weight=.03)
    if (training_spec(plan, "a2", plan["dataset"], 36) != expected
            or plan["save_every"] != low["save_every"] or prior["training"] != archive["training"]["a2_low"]):
        raise ValueError("A2-mid must match A2-low except for the 0.03 mixed loss and run identity")
    low_dir = outputs / run_path(low, "a2", low["dataset"], 36)
    for name in ("train_log.csv", "config.json"):
        if not (low_dir / name).is_file():
            raise FileNotFoundError(low_dir / name)
    return prior, archive, models, normalization


def pairing(plan, outputs, prior, archive, mid, metrics, rows, names):
    """Compare all four pre-intervention A2 histories and the seven replayed paths."""
    low = archive["plan"]
    steps = list(range(plan["eval_every"], plan["mixed_after"] + 1, plan["eval_every"]))
    low_counts = early_counts(low, "a2", outputs, steps)
    mid_counts = early_counts(plan, "a2", outputs, steps)
    previous = {r["step"]: r for r in archive["pairing"]["pre_intervention"]["a2"]}
    before = []
    for step in steps:
        old = previous.get(step, {})
        values = {"on": old.get("on"), "off": old.get("off"),
                  "low": low_counts.get(step), "mid": mid_counts.get(step)}
        matched = (old.get("matched", False) and old.get("low") is not None
                   and all(row == old["low"] for row in values.values()))
        before.append({"step": step, **values, "matched": matched})

    refs = {name: prior["metrics"][key] for name, key in REPLAY.items()}
    refs["mid_b0"] = mid["last_val"]
    deltas = {}
    for key, expected in refs.items():
        diff = {k: metrics[key][k] - expected[k] for k in (*COUNTS, "tn") if metrics[key][k] != expected[k]}
        if diff:
            deltas[key] = diff
    source_ref = prior["source_pairs"]
    aligned = names == source_ref["sources"] and list(COUNTS) == source_ref["columns"]
    mismatches = [key for key, old in REPLAY.items() if rows[key] != source_ref["counts_by_source"][old]]
    valid = bool(before) and all(r["matched"] for r in before) and aligned and not deltas and not mismatches
    return {"passed": valid, "pre_intervention": before, "sources_aligned": aligned,
            "replay_count_deltas": deltas, "source_count_mismatches": mismatches, "reference_paths": REPLAY}


def screen(plan, outputs, checkpoints, data_root, device):
    check_plan_device(plan, device)
    revision = code_commit()
    seed = plan["seeds"][0]
    configure_seed(seed, True)
    prior, archive, models, normalization = check_reference(plan, outputs, checkpoints, device)
    mid = complete_runs(outputs, plan)[seed]["a2"]
    loaded, configs = load_phase(plan, outputs, checkpoints, revision, device)
    low_dir = outputs / run_path(archive["plan"], "a2", plan["dataset"], seed)
    low_config = read(low_dir / "config.json")
    for field in (*PAIR_FIELDS, "initialization"):
        if configs["a2"][field] != low_config[field]:
            raise ValueError(f"A2-mid changed {field} relative to A2-low")
    models["a2_mid"] = loaded["a2"].requires_grad_(False).eval()

    data = ChangeDataset(data_root, plan["dataset"], "val", normalization=normalization)
    names = sources(data.names, 64, device)
    loader = DataLoader(data, batch_size=plan["batch_size"], num_workers=2 if device.type == "cuda" else 0)
    print("Evaluating low/mid x B0/B1 and five controls", flush=True)
    metrics, rows = evaluate_paths(models, loader, device)
    matched = pairing(plan, outputs, prior, archive, mid, metrics, rows, names)
    intervals = summarize_pairs(rows)
    print("Pairing:", matched["passed"], "Timing five paths", flush=True)
    configure_seed(seed, False)
    samples = [gpu_usage(plan["gpu"])] if device.type == "cuda" else []
    timing = timing_paths(models, device, plan["benchmark"])
    if samples:
        samples.append(gpu_usage(plan["gpu"]))
    shared = any(s["compute_processes"] > 1 for s in samples)
    decision = decide(metrics, {} if shared else timing, matched["passed"])
    training = {k: archive["training"][k] for k in ("a0", "a1", "a2_on", "a2_off", "a5_on", "a2_low")}
    report = {
        "status": "completed", "code_commit": revision, "plan": plan, "completed_at": now(),
        "split": "val", "step": plan["steps"], "tiles": len(data), "physical_gpu": plan["gpu"] if samples else None,
        "training": {**training, "a2_mid": mid}, "pairing": matched, "metrics": metrics,
        "source_pairs": {**intervals, "columns": COUNTS, "sources": names, "counts_by_source": rows},
        "distance_bands": prior["distance_bands"], "timing": timing, "gpu_samples": samples,
        "timing_shared": shared, "decision": decision,
    }
    save_json(outputs / plan["version"] / "Run3-C_screen_report.json", report)
    for arm, row in metrics.items():
        action = decision["candidates"].get(arm, {}).get("action", "control")
        print(f"{arm}: F1={row['f1']:.5%} mixed={row['mixed_f1']:.5%} "
              f"pure_fp={row['pure_bg_fp']} pure_fn={row['pure_change_fn']} {action}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--outputs", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--checkpoints", type=Path, default=CKPT_ROOT)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check-reference", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan = read(args.plan)
    if args.check_reference:
        _, _, models, _ = check_reference(plan, args.outputs, args.checkpoints)
        print("Frozen checkpoints:", list(models), "step", plan["steps"])
        return
    screen(plan, args.outputs, args.checkpoints, args.data_root, torch.device(args.device))


if __name__ == "__main__":
    main()
