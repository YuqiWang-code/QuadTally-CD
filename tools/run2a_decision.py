"""Screen the seven Run2-A validation readouts at a single training seed."""

from tools.summarize import COUNTS, SCORES

CONTROLS = ("a0", "a1", "a2")
CANDIDATES = ("a5", "a5_beta0", "a5_lambda", "a5_gate")
ARMS = CONTROLS + CANDIDATES


def differences(row, reference):
    return {
        **{k + "_pp": 100 * (row[k] - reference[k]) for k in SCORES},
        **{k: row[k] - reference[k] for k in COUNTS + ("tp", "fp", "fn", "tn")},
    }


def comparable_timing(timing):
    """Check the shared conditions of the interleaved GPU measurement."""
    if not timing or any(arm not in timing for arm in ARMS):
        return False
    base = timing["a0"]
    fields = ("device", "hardware", "visible_devices", "torch", "threads", "precision", "size",
              "batch_size", "mode", "input", "schedule", "warmup", "runs")
    return (base["device"].startswith("cuda") and bool(base["visible_devices"])
            and base["mode"] == "single" and base["schedule"] == "interleaved"
            and base["precision"] == "fp32" and base["size"] == 256 and base["batch_size"] == 1
            and base["warmup"] >= 50 and base["runs"] >= 300
            and all(timing[arm][key] == base[key] for arm in ARMS for key in fields))


def decide(metrics, timing, gates):
    """Keep accuracy and latency decisions separate for every candidate."""
    measured = comparable_timing(timing)
    candidates = {}
    for arm in CANDIDATES:
        delta = {other: differences(metrics[arm], metrics[other]) for other in ARMS if other != arm}
        pure_reference = "a2" if arm == "a5" else "a5"
        checks = {
            "f1_floor_vs_a0": delta["a0"]["f1_pp"] >= gates["baseline_f1_floor_pp"] - 1e-12,
            "f1_gain_vs_a1": delta["a1"]["f1_pp"] > 0,
            "mixed_gain_vs_a1": delta["a1"]["mixed_f1_pp"] > 0,
            "fewer_pure_bg_fp": delta[pure_reference]["pure_bg_fp"] < 0,
            "fewer_pure_change_fn": delta[pure_reference]["pure_change_fn"] < 0,
        }
        if arm in ("a5_lambda", "a5_gate"):
            direct = delta["a5_beta0"]
            checks["f1_floor_vs_beta0"] = direct["f1_pp"] >= gates["blend_f1_floor_pp"] - 1e-12
            checks["mixed_gain_vs_beta0"] = direct["mixed_f1_pp"] >= gates["blend_min_mixed_gain_pp"] - 1e-12
        if arm == "a5_gate":
            checks["f1_preserved_vs_lambda"] = delta["a5_lambda"]["f1_pp"] >= 0
            checks["mixed_gain_vs_lambda"] = delta["a5_lambda"]["mixed_f1_pp"] > 0

        reduction = 100 * (1 - timing[arm]["p50_ms"] / timing["a0"]["p50_ms"]) if measured else None
        speed_pass = reduction >= gates["min_p50_reduction_pct"] - 1e-12 if measured else None
        accuracy_pass = all(checks.values())
        if not accuracy_pass:
            action = "revise_readout"
        elif not measured:
            action = "measure_latency"
        elif not speed_pass:
            action = "optimize_latency"
        else:
            action = "confirm_candidate"
        candidates[arm] = {
            "action": action, "accuracy_pass": accuracy_pass, "checks": checks,
            "pure_reference": pure_reference, "delta_vs": delta,
            "speed": {"target_measurement": measured, "p50_reduction_pct": reduction,
                      "meets_target": speed_pass},
        }
    return {"scope": "single_seed_screen", "controls": list(CONTROLS), "candidates": candidates}
