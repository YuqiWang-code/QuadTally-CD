"""Lock B3 on development data and evaluate the frozen rule on paired sources."""

from tools.run2b_decision import _measures, _subtract, comparable_timing, paired_intervals

PATHS = ("b0", "b1", "b2", "b3")
ARMS = (*PATHS, "a0", "a1", "a2_on", "a2_off", "a5_beta0_on")
BOOTSTRAP = {"draws": 10000, "seed": 36}
GATES = {"baseline_f1_floor_pp": -0.3, "min_p50_reduction_pct": 15,
         "min_mixed_gain_retained": 0.5, "min_pure_reduction_retained": 0.5}
PAIRS = (("b1", "b0"), ("b2", "b1"), ("b2", "b0"), ("b3", "b2"), ("b3", "b0"),
         *((path, "a1") for path in PATHS),
         *(("b3", ref) for ref in ("a0", "a5_beta0_on", "a2_on", "a2_off")))


def comparisons(values):
    return {f"{left}_minus_{right}": _subtract(values[left], values[right]) for left, right in PAIRS}


def summarize_pairs(rows):
    return paired_intervals(rows, comparisons=comparisons, **BOOTSTRAP)


def _targets(metrics):
    """Use the split's own A1 and A2 endpoints, including for dev selection."""
    a1, on, off = (metrics[k] for k in ("a1", "a2_on", "a2_off"))
    mixed = a1["mixed_f1"] + GATES["min_mixed_gain_retained"] * (on["mixed_f1"] - a1["mixed_f1"])
    limits = {k: on[k] - GATES["min_pure_reduction_retained"] * (on[k] - off[k])
              for k in ("pure_bg_fp", "pure_change_fn")}
    return {"mixed_f1_min": mixed, "max_errors": limits}


def _regions(row, metrics, targets):
    return {
        "keep_mixed_gain": (row["mixed_f1"] >= targets["mixed_f1_min"]
                            and row["mixed_f1"] > metrics["a1"]["mixed_f1"]),
        **{key: row[key] <= limit and row[key] < metrics["a2_on"][key]
           for key, limit in targets["max_errors"].items()},
    }


def select_tau(metrics, taus):
    """Choose dev F1 among eligible rules, preferring fewer interventions on ties."""
    targets = _targets(metrics)
    trials = []
    for index, tau in enumerate(taus):
        key = f"tau_{index}"
        row = metrics[key]
        checks = _regions(row, metrics, targets)
        trials.append({"index": index, "key": key, "tau": tau,
                       **{k: row[k] for k in ("f1", "mixed_f1", "pure_bg_fp", "pure_change_fn")},
                       "checks": checks, "mechanism_pass": all(checks.values())})
    eligible = [trial for trial in trials if trial["mechanism_pass"]]
    if eligible:
        chosen = max(eligible, key=lambda t: (t["f1"], t["tau"] is None, t["tau"]))
        reason = "best_eligible_dev_f1"
    else:
        chosen = trials[taus.index(None)]
        reason = "no_eligible_rule_keep_b0"
    return {"tau": chosen["tau"], "index": chosen["index"], "reason": reason,
            "targets": targets, "trials": trials}


def decide(metrics, timing, paired):
    """B3 alone can advance. B0, B1 and B2 remain interpretable controls."""
    targets = _targets(metrics)
    measured = comparable_timing(timing, ("a0", *PATHS))
    contrasts = comparisons({arm: _measures(metrics[arm]) for arm in ARMS})
    results = {}
    for arm in PATHS:
        row = metrics[arm]
        checks = _regions(row, metrics, targets)
        mechanism = all(checks.values()) if paired else None
        checks.update(f1_above_a1=row["f1"] > metrics["a1"]["f1"],
                      f1_floor_vs_a0=100 * (row["f1"] - metrics["a0"]["f1"])
                      >= GATES["baseline_f1_floor_pp"] - 1e-12)
        reduction = 100 * (1 - timing[arm]["p50_ms"] / timing["a0"]["p50_ms"]) if measured else None
        fast = reduction >= GATES["min_p50_reduction_pct"] - 1e-12 if measured else None
        results[arm] = {"mechanism_pass": mechanism, "accuracy_pass": all(checks.values()) if paired else None,
                        "checks": checks, "targets": targets,
                        "speed": {"p50_reduction_pct": reduction, "meets_target": fast}}
    b3 = results.pop("b3")
    if not paired:
        action = next_step = "investigate_pairing"
    elif not b3["accuracy_pass"]:
        action = "revise_accuracy" if b3["mechanism_pass"] else "revise_tradeoff"
        improved = metrics["b3"]["mixed_f1"] > metrics["b0"]["mixed_f1"]
        pure_or_global_failed = any(not value for k, value in b3["checks"].items() if k != "keep_mixed_gain")
        next_step = "diagnose_count_direction" if improved and pure_or_global_failed else "evaluate_a2_mid"
    elif not measured:
        action = next_step = "measure_latency"
    elif not b3["speed"]["meets_target"]:
        action = next_step = "optimize_latency"
    else:
        action, next_step = "confirm_candidate", "confirm_seeds_42_73"
    b3["action"] = action
    return {"scope": "single_seed_frozen_count_screen", "paired": paired, "contrasts": contrasts,
            "candidates": {"b3": b3}, "controls": results, "next_step": next_step}
