"""Report paired validation differences and apply the thresholds in a Run plan."""

import argparse
import json
import statistics
from pathlib import Path

from models.experiment import plan_seeds, run_path, save_json


SCORES = ("recall", "precision", "oa", "f1", "iou", "kappa", "mixed_f1")
COUNTS = ("pure_bg_fp", "pure_change_fn", "mixed_fp", "mixed_tp", "mixed_fn")


def stats(values):
    return {"mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else None}


def complete_runs(outputs, plan):
    rows = {}
    if not (plan.get("approved") and plan["paired_init"] and plan["deterministic"]):
        raise ValueError("Paired confirmation requires an approved strict plan")
    seeds = plan_seeds(plan)
    staged = ("Run2-A", "Run2-B", "Run3-A", "Run3-C", "Run4-A", "Run4-B0")
    minimum = 1 if plan["run"] in staged else plan["gates"]["min_paired_wins"]
    if len(set(seeds)) != len(seeds) or len(seeds) < minimum:
        raise ValueError("Too few distinct paired seeds")
    controls = None
    for seed in seeds:
        arms = {}
        for arm in plan["variants"]:
            directory = outputs / run_path(plan, arm, plan["dataset"], seed)
            config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            row = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            for key in ("partition", "steps", "batch_size", "warmup", "lr", "weight_decay",
                        "mixed_after", "mixed_weight", "eval_every", "threshold", "paired_init", "deterministic"):
                if config.get(key) != plan.get(key):
                    raise ValueError(f"{directory}: {key} differs from plan")
            settings = {k: config[k] for k in ("pretrained", "normalization", "workers", "device",
                                               "training_pairs", "validation_pairs")}
            if controls is None:
                controls = settings
            elif controls != settings:
                raise ValueError(f"{directory}: different data, device or initialization settings")
            expected = {"seed": seed, "dataset": plan["dataset"], "variant": arm, "steps": plan["steps"],
                        "version": plan["version"], "run": plan["run"]}
            if any(config[k] != v or row[k] != v for k, v in expected.items()):
                raise ValueError(f"{directory}: run identity mismatch")
            if row["step"] != plan["steps"] or row["code_commit"] != config["code_commit"]:
                raise ValueError(f"{directory}: incomplete or mismatched result")
            arms[arm] = row
        rows[seed] = arms
    commits = {r["code_commit"] for arms in rows.values() for r in arms.values()}
    if len(commits) != 1 or "unversioned" in commits or any(c.endswith("-dirty") for c in commits):
        raise ValueError("Paired experiments used different code revisions")
    return rows


def paired_results(rows, candidate, tag):
    """Summarize within-seed differences, with fractions converted to points."""
    variants = next(iter(rows.values()))
    aggregate = {}
    comparisons = {}
    for arm in variants:
        aggregate[arm] = {k: stats([group[arm][tag][k] for group in rows.values()])
                          for k in SCORES + COUNTS}
        if arm == candidate:
            continue
        differences = {}
        for seed, group in rows.items():
            a, b = group[candidate][tag], group[arm][tag]
            differences[seed] = {**{k + "_pp": 100 * (a[k] - b[k]) for k in SCORES},
                                 **{k: a[k] - b[k] for k in COUNTS}}
        comparisons[arm] = {
            "per_seed": differences,
            "delta": {k: stats([d[k] for d in differences.values()])
                      for k in next(iter(differences.values()))},
            "f1_wins": sum(d["f1_pp"] > 0 for d in differences.values()),
        }
    return {"metrics": aggregate, "candidate_minus_control": comparisons}


def training_decision(rows, comparisons, gate):
    reference = comparisons[gate["baseline"]]["delta"]
    simple = comparisons[gate["truncated"]]
    independent = comparisons[gate["independent"]]
    delta = independent["delta"]
    checks = {
        "parameter_budget": all(g[gate["candidate"]]["parameters"] < gate["max_parameters"]
                                for g in rows.values()),
        "vs_original": reference["f1_pp"]["mean"] >= gate["baseline_f1_floor_pp"] - 1e-12,
        "beats_truncated": simple["delta"]["f1_pp"]["mean"] > 0,
        "beats_independent": delta["f1_pp"]["mean"] > 0 and delta["iou_pp"]["mean"] > 0,
        "repeated": min(simple["f1_wins"], independent["f1_wins"]) >= gate["min_paired_wins"],
        "mixed_preserved": delta["mixed_f1_pp"]["mean"] >= 0,
        "pure_errors_reduced": delta["pure_bg_fp"]["mean"] < 0 and delta["pure_change_fn"]["mean"] < 0,
    }
    if all(checks.values()):
        action = "advance_to_diagnostics"
    elif not checks["parameter_budget"] or not checks["vs_original"] or not checks["beats_independent"]:
        action = "stop_candidate"
    else:
        action = "revise"
    return {"action": action, "checks": checks,
            "six_metrics_all_positive_vs_independent": all(delta[k + "_pp"]["mean"] > 0 for k in SCORES[:6])}


def correction_decision(reports, gate):
    points = [r["recall_pct"][str(gate["recall_pct"])] for r in reports]
    if not all(p["exact"] and p.get("h_exact") and p.get("h_retention") is not None
               and p.get("mixed_tp_retention") is not None for p in points):
        return {"action": "inconclusive", "reason": "unattainable recall or empty reference set"}
    def delta(key, control="single"):
        return statistics.mean(p["asymmetric"][key] - p[control][key] for p in points)

    checks = {
        "f1_improved": delta("f1") > 0,
        "mixed_preserved": delta("mixed_f1") >= 0,
        "pure_errors_reduced": delta("pure_bg_fp") < 0 and delta("pure_change_fn") < 0,
        "mixed_tp_retention": min(p["mixed_tp_retention"] for p in points) >= gate["min_mixed_tp_retention"],
        "h_retention": min(p["h_retention"] for p in points) >= gate["min_h_retention"],
        "beats_range": delta("f1", "range_squared") > 0,
    }
    return {"action": "retain_correction" if all(checks.values()) else "revise_correction",
            "checks": checks, "strict_h": min(p["h_retention"] for p in points) >= gate["strict_h_retention"]}


def speed_decision(baseline, candidate, gate):
    for key in ("device", "visible_devices", "hardware", "precision", "size", "batch_size", "threads", "torch", "input",
                "mode", "warmup", "runs", "code_commit", "schedule"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Benchmark mismatch: {key}")
    if (baseline["variant"], candidate["variant"]) != (gate["baseline"], gate["candidate"]):
        raise ValueError("Expected benchmark pair in baseline, candidate order")
    reduction = 100 * (1 - candidate["p50_ms"] / baseline["p50_ms"])
    measured = (baseline["device"].startswith("cuda") and baseline["size"] == 256
                and baseline["schedule"] == "interleaved"
                and baseline["batch_size"] == 1 and baseline["precision"] == "fp32"
                and baseline["mode"] == "single" and baseline["warmup"] >= 50 and baseline["runs"] >= 300
                and all(b.get("checkpoint") for b in (baseline, candidate)))
    return {"p50_reduction_pct": reduction, "target_measurement": measured,
            "meets_target": reduction >= gate["min_p50_reduction_pct"] - 1e-12 if measured else None}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(plan, outputs, diagnostics=None, timing=None):
    gate = plan["gates"]
    rows = complete_runs(outputs, plan)
    report = {"plan": plan, "arms_by_seed": rows}
    for tag in ("last_val", "best_val"):
        report[tag] = paired_results(rows, gate["candidate"], tag)
    report["decision"] = training_decision(rows, report["last_val"]["candidate_minus_control"], gate)
    revision = next(iter(rows.values()))[gate["candidate"]]["code_commit"]
    evidence = {"dataset": plan["dataset"], "version": plan["version"], "run": plan["run"],
                "training_commit": revision, "step": plan["steps"]}
    if diagnostics:
        if report["decision"]["action"] != "advance_to_diagnostics":
            raise ValueError("Training criteria do not support a correction decision")
        items = [read(path) for path in diagnostics]
        match = {**evidence, "split": "val", "variant": "a5_17", "a2_step": plan["steps"],
                 "alpha": 0.4, "range_alpha": 0.5}
        if (sorted(r["seed"] for r in items) != sorted(rows)
                or any(r.get(k) != v for r in items for k, v in match.items())):
            raise ValueError("Supply one paired final-step A5-17 validation diagnosis per seed")
        report["correction"] = correction_decision(items, gate["correction"])
        report["calibration"] = {r["seed"]: r["calibration"] for r in items}
        report["correction"]["per_seed"] = {
            r["seed"]: r["recall_pct"][str(gate["correction"]["recall_pct"])] for r in items}
    if timing:
        pair = [read(path) for path in timing]
        match = {**evidence, "seed": plan_seeds(plan)[0]}
        if any(b.get(k) != v for b in pair for k, v in match.items()):
            raise ValueError("Benchmark the final weights of the first planned seed")
        report["speed"] = {**speed_decision(*pair, gate), "measurements": pair}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, nargs="+")
    parser.add_argument("--timing", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--require-advance", action="store_true")
    args = parser.parse_args()
    plan = read(args.plan)
    result = summarize(plan, args.outputs, args.diagnostics, args.timing)
    print(json.dumps({k: result[k] for k in ("decision", "correction", "speed") if k in result}, indent=2))
    if args.require_advance and result["decision"]["action"] != "advance_to_diagnostics":
        parser.error("Training criteria do not support proceeding to diagnostics")
    if not args.dry_run:
        name = "_".join(k for k in ("correction", "speed") if k in result) or "main"
        save_json(args.outputs / plan["version"] / f"{plan['run']}_{name}_report.json", result)


if __name__ == "__main__":
    main()
