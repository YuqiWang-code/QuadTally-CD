"""Run3-A comparisons for paired source resamples and observed validation counts."""

from tools.run2b_decision import _measures, _subtract, comparable_timing

LEVELS = ("on", "off", "low")
PATHS = ("a2", "a5", "a5_beta0", "a5_center")
ARMS = ("a0", "a1", *(f"{path}_{level}" for level in LEVELS for path in PATHS))
CANDIDATES = tuple(f"{path}_low" for path in PATHS)


def comparisons(values):
    """Use the same contrasts for single observations and joint bootstrap samples."""
    out = {}

    def compare(left, right, name=None):
        out[name or f"{left}_minus_{right}"] = _subtract(values[left], values[right])

    for path in PATHS:
        for a, b in (("low", "on"), ("low", "off"), ("off", "on")):
            compare(f"{path}_{a}", f"{path}_{b}")
    for level in LEVELS:
        full, direct, center = (f"{p}_{level}" for p in PATHS[1:])
        independent = f"a2_{level}"
        compare(direct, independent, f"training_{level}")
        compare(full, direct, f"readout_{level}")
        compare(center, direct, f"relative_{level}")
        compare(full, center, f"shift_{level}")
        compare(center, independent)
        compare(full, independent)
    for effect in ("training", "readout", "relative", "shift"):
        for ref in ("on", "off"):
            out[f"{effect}_low_minus_{ref}"] = _subtract(out[f"{effect}_low"], out[f"{effect}_{ref}"])
    for arm in CANDIDATES:
        for control in ("a0", "a1", "a2_off", arm[:2] + "_on", arm[:2] + "_off", "a5_beta0_on"):
            compare(arm, control)
    return out


def decide(metrics, timing, gates, paired):
    deltas = comparisons({name: _measures(metrics[name]) for name in ARMS})
    measured = comparable_timing(timing, ARMS)
    a0, a1 = metrics["a0"], metrics["a1"]
    candidates = {}
    for arm in CANDIDATES:
        family = arm[:2]
        row, on, off = metrics[arm], metrics[family + "_on"], metrics[family + "_off"]
        # All A5 paths use the full A5 endpoints so a weak readout cannot lower its target.
        mixed_target = a1["mixed_f1"] + gates["min_mixed_gain_retained"] * (on["mixed_f1"] - a1["mixed_f1"])
        limits = {k: on[k] - gates["min_pure_reduction_retained"] * (on[k] - off[k])
                  for k in ("pure_bg_fp", "pure_change_fn")}
        checks = {
            "keep_mixed_gain": row["mixed_f1"] >= mixed_target and row["mixed_f1"] > a1["mixed_f1"],
            **{k: row[k] <= limit and row[k] < on[k] for k, limit in limits.items()},
        }
        mechanism = all(checks.values()) if paired else None
        checks.update(f1_above_a1=row["f1"] > a1["f1"],
                      f1_floor_vs_a0=100 * (row["f1"] - a0["f1"]) >= gates["baseline_f1_floor_pp"] - 1e-12)
        accuracy = all(checks.values()) if paired else None
        reduction = 100 * (1 - timing[arm]["p50_ms"] / timing["a0"]["p50_ms"]) if measured else None
        fast = reduction >= gates["min_p50_reduction_pct"] - 1e-12 if measured else None
        if not paired:
            action = "investigate_pairing"
        elif not mechanism:
            action = "revise_tradeoff"
        elif not accuracy:
            action = "revise_accuracy"
        elif not measured:
            action = "measure_latency"
        elif not fast:
            action = "optimize_latency"
        else:
            action = "confirm_candidate"
        candidates[arm] = {
            "action": action, "mechanism_pass": mechanism, "accuracy_pass": accuracy,
            "checks": checks, "targets": {"mixed_f1_min": mixed_target, "max_errors": limits},
            "speed": {"p50_reduction_pct": reduction, "meets_target": fast},
        }
    return {"scope": "single_seed_screen", "paired": paired, "contrasts": deltas, "candidates": candidates}
