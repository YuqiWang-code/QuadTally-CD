"""Evaluate seven locked Run4-A checkpoints and twelve frozen controls on LEVIR val."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.data import ChangeDataset
from models.experiment import check_plan_device, code_commit, save_json
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools.queue_run import gpu_usage, now
from tools.run2a_source_pairs import COUNTS
from tools.run4a_cost import network_cost
from tools.run4a_decision import comparisons, decide, difference, intervals
from tools.run4a_eval import evaluate_paths, timing_paths, trained_paths
from tools.run4a_plan import (PLAN, check_tiles, completed_stage, frozen_sources, read, selection_path,
                             selection_record, validate_plan)
from tools.screen_run2b import load_phase
from tools.summarize import SCORES


def reference(plan, outputs):
    """Run3-C already includes the aligned Run2-A/B and Run3-A/B source counts."""
    ref = plan["reference"]
    report = read(outputs / ref["version"] / (ref["run"] + "_screen_report.json"))
    old = report["plan"]
    if (report["status"] != "completed" or not report["pairing"]["passed"] or report["split"] != "val"
            or report["code_commit"] != ref["code_commit"] or report["step"] != plan["steps"]
            or any(old[k] != ref[k] for k in ("version", "run", "partition"))
            or any(old[k] != plan[k] for k in ("seeds", "dataset", "threshold", "batch_size"))
            or report["source_pairs"]["columns"] != list(COUNTS)):
        raise ValueError("Expected the paired Run3-C validation archive")
    return report


def check_replay(training, metrics, rows):
    mismatches = {}
    for arm, scores in metrics.items():
        observed = np.sum(rows[arm], axis=0)
        if observed.tolist() != [scores[k] for k in COUNTS]:
            mismatches[arm] = "source_totals"
        elif arm in training:
            expected = training[arm]["last_val"]
            deltas = {k: scores[k] - expected[k] for k in (*COUNTS, "tn") if scores[k] != expected[k]}
            if deltas:
                mismatches[arm] = deltas
    return {"passed": not mismatches, "mismatches": mismatches}


def historical_comparison(prior, names, metrics, rows, bootstrap, chosen):
    """A shared validation sample permits paired deltas, not an isolated architecture claim."""
    paired = prior["source_pairs"]
    if names != paired["sources"]:
        raise ValueError("Run4-A and Run3-C validation sources differ")
    old = paired["counts_by_source"]
    comparisons = [("a0", "a0"), ("a2", "a1"), ("a2", "a2_off"), ("a2", "a2_on"),
                   ("a2", "low_b0"), ("a2", "low_b1"), ("a2", "mid_b0"), ("a2", "mid_b1"),
                   ("a2", "a5_beta0_on")]
    comparisons.extend((arm, "low_b0") for arm in (chosen, "a2_d", chosen + "d"))
    merged = {arm: rows[arm] for arm, _ in comparisons}
    deltas = {}
    for arm, key in comparisons:
        scores = prior["metrics"][key]
        if len(old[key]) != len(names) or np.sum(old[key], axis=0).tolist() != [scores[k] for k in COUNTS]:
            raise ValueError(f"Invalid historical source totals for {key}")
        merged["v1_" + key] = old[key]
        deltas[f"{arm}_minus_v1_{key}"] = difference(metrics[arm], scores)
    pairs = [(arm, "v1_" + key) for arm, key in comparisons]
    return {"scope": "descriptive_only", "training_partitions": ["full", "source80"],
            "reference_commit": prior["code_commit"], "prior_releases": prior["plan"]["reference"],
            "deltas": deltas, "source_pairs": intervals(merged, pairs, bootstrap)}


def path_costs(chosen):
    cd = chosen + "d"
    costs = {arm: network_cost(arm) for arm in trained_paths(chosen)}
    costs.update(a2_fixed=network_cost("a2", fixed=True), c_fixed=network_cost(chosen, fixed=True),
                 d_off=costs["a2"], cd_no_c=costs["a2_d"], cd_no_d=costs[chosen], cd_off=costs["a2"],
                 d_no_affinity=network_cost("a2_d", use_affinity=False),
                 cd_no_affinity=network_cost(cd, use_affinity=False),
                 d_uniform=network_cost("a2_d", uniform=True), cd_uniform=network_cost(cd, uniform=True))
    costs.update(d_fixed=costs["a2_fixed"], cd_fixed=costs["c_fixed"])
    for arm, parent in frozen_sources(chosen).items():
        costs[arm] = {**costs[arm], "active_parameters": costs[arm]["parameters"],
                      "parameters": costs[parent]["parameters"]}
    return costs


def screen(plan, outputs, checkpoints, data_root, device):
    validate_plan(plan)
    check_plan_device(plan, device)
    revision = code_commit()
    prior = reference(plan, outputs)
    selection = read(selection_path(plan, outputs))
    chosen = selection["chosen"]
    arms = trained_paths(chosen)
    training = completed_stage(plan, outputs, revision, arms)
    if selection != selection_record(plan, revision, training):
        raise ValueError("Run4-A selection differs from the six completed controls")
    configure_seed(plan["seeds"][0], True)
    models, configs = load_phase({**plan, "variants": arms}, outputs, checkpoints, revision, device)
    for arm in arms[1:]:
        if configs[arm]["initialization"] != configs["a2"]["initialization"]:
            raise ValueError(f"Different IAILD transfer in {arm}")
    data = ChangeDataset(data_root, plan["dataset"], "val", normalization=configs["a2"]["normalization"])
    names = check_tiles(data.names, plan["validation_pairs"])
    loader = DataLoader(data, batch_size=plan["batch_size"], num_workers=2 if device.type == "cuda" else 0)
    metrics, rows = evaluate_paths(models, loader, device, chosen)
    pairing = check_replay(training, metrics, rows)
    costs = path_costs(chosen)
    for arm in arms:
        if any(costs[arm][k] != training[arm][k] for k in ("parameters", "conv_macs")):
            raise ValueError(f"Hard-mask and training path cost mismatch for {arm}")
    params = {arm: cost["parameters"] for arm, cost in costs.items()}
    report = {
        "status": "completed" if pairing["passed"] else "pairing_failed",
        "code_commit": revision, "plan": plan, "step": plan["steps"], "split": "val", "tiles": len(data),
        "selection": selection, "training": training, "metrics": metrics, "pairing": pairing,
        "costs": costs, "frozen_parameters": {k: n for k, n in params.items() if k not in training},
        "decision": decide(metrics, params, chosen, plan["gates"], pairing["passed"]),
    }
    path = outputs / plan["version"] / "Run4-A_screen_report.json"
    if not pairing["passed"]:
        save_json(path, report)
        raise ValueError(f"Investigate Run4-A replay: {pairing['mismatches']}")
    report["source_pairs"] = intervals(rows, comparisons(chosen), plan["bootstrap"], chosen)
    primary = report["source_pairs"]["contrasts"][chosen + "d_minus_a2"]["f1_pp"]
    lo, hi = primary["percentile_95"]
    report["decision"].update(primary_interval_pp=[lo, hi],
                              primary_interval_includes_zero=lo <= 0 <= hi,
                              interval_scope="conditional_on_selected_context_and_seed")
    report["history"] = historical_comparison(prior, names, metrics, rows, plan["bootstrap"], chosen)
    configure_seed(plan["seeds"][0], False)
    samples = [gpu_usage(plan["gpu"])] if device.type == "cuda" else []
    report["timing"] = timing_paths(models, device, plan["benchmark"], chosen)
    if samples:
        samples.append(gpu_usage(plan["gpu"]))
    report.update(completed_at=now(), timing_shared=any(s["compute_processes"] > 1 for s in samples),
                  physical_gpu=plan["gpu"] if samples else None)
    save_json(path, report)
    for arm, row in metrics.items():
        print(arm, " ".join(f"{k}={row[k]:.5%}" for k in SCORES))
    print("Decision:", report["decision"]["action"])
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
    plan = read(args.plan)
    torch.set_num_threads(4)
    if args.check_reference:
        validate_plan(plan)
        prior = reference(plan, args.outputs)
        print("Descriptive history:", prior["code_commit"], prior["source_pairs"]["n_sources"], "sources")
        return
    screen(plan, args.outputs, args.checkpoints, args.data_root, torch.device(args.device))


if __name__ == "__main__":
    main()
