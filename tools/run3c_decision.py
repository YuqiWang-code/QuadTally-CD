"""A2-mid paired supervision and count-rule effects at the fixed final step."""

from tools.run2b_decision import _measures, _subtract, comparable_timing, paired_intervals
from tools.run3b_decision import BOOTSTRAP, GATES, _regions, _targets

REFERENCES = ("a0", "a1", "a2_off", "a2_on", "a5_beta0_on")
PRIMARY, SECONDARY = "mid_b0", "mid_b1"
TIMED = ("a0", "low_b0", "low_b1", PRIMARY, SECONDARY)
ARMS = (*REFERENCES, *TIMED[1:])


def comparisons(values):
    """Apply the same fifteen contrasts to observations and joint source draws."""
    effects = {f"{arm}_minus_{ref}": _subtract(values[arm], values[ref])
               for arm in (PRIMARY, SECONDARY) for ref in REFERENCES}
    for rule in ("b0", "b1"):
        effects[f"mid_{rule}_minus_low_{rule}"] = _subtract(values[f"mid_{rule}"], values[f"low_{rule}"])
    for dose in ("low", "mid"):
        effects[f"{dose}_b1_minus_{dose}_b0"] = _subtract(values[f"{dose}_b1"], values[f"{dose}_b0"])
    effects["readout_mid_minus_low"] = _subtract(effects["mid_b1_minus_mid_b0"], effects["low_b1_minus_low_b0"])
    return effects


def summarize_pairs(rows):
    return paired_intervals(rows, comparisons=comparisons, **BOOTSTRAP)


def decide(metrics, timing, paired):
    """Keep the primary endpoint fixed even when only the secondary endpoint passes."""
    targets = _targets(metrics)
    contrasts = comparisons({arm: _measures(metrics[arm]) for arm in ARMS})
    measured = comparable_timing(timing, TIMED)
    candidates = {}
    for arm in (PRIMARY, SECONDARY):
        row = metrics[arm]
        checks = _regions(row, metrics, targets)
        mechanism = all(checks.values()) if paired else None
        checks.update(f1_above_a1=row["f1"] > metrics["a1"]["f1"],
                      f1_floor_vs_a0=contrasts[f"{arm}_minus_a0"]["f1_pp"] >= GATES["baseline_f1_floor_pp"] - 1e-12)
        accuracy = all(checks.values()) if paired else None
        reduction = 100 * (1 - timing[arm]["p50_ms"] / timing["a0"]["p50_ms"]) if measured else None
        fast = reduction >= GATES["min_p50_reduction_pct"] - 1e-12 if measured else None
        if not paired:
            action = next_step = "investigate_pairing"
        elif not accuracy:
            action = "revise_accuracy" if mechanism else "revise_tradeoff"
            next_step = "study_boundary_costs"
        elif not measured:
            action = next_step = "measure_latency"
        elif not fast:
            action = next_step = "optimize_latency"
        else:
            action, next_step = "confirm_candidate", "confirm_seeds_42_73"
        candidates[arm] = {
            "action": action, "next_step": next_step, "mechanism_pass": mechanism, "accuracy_pass": accuracy,
            "checks": checks, "targets": targets, "speed": {"p50_reduction_pct": reduction, "meets_target": fast},
        }
    return {"scope": "single_seed_mid_screen", "paired": paired, "contrasts": contrasts,
            "primary": PRIMARY, "secondary": SECONDARY, "candidates": candidates,
            "next_step": candidates[PRIMARY]["next_step"]}
