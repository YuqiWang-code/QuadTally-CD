"""Paired supervision, training and readout contrasts for Run2-B."""

import math

import numpy as np

from tools.summarize import COUNTS, SCORES

ARMS = ("a0", "a1", "a2_on", "a5_on", "a5_beta0_on", "a2_off", "a5_off", "a5_beta0_off")
PURE_REFERENCE = {"a2_off": "a2_on", "a5_off": "a2_off", "a5_beta0_off": "a5_off"}
CANDIDATES = tuple(PURE_REFERENCE)


def _subtract(a, b):
    return {key: value - b[key] for key, value in a.items()}


def _contrasts(values):
    """Apply identical comparisons to observed metrics and paired bootstrap draws."""
    out = {"a1_minus_a0": _subtract(values["a1"], values["a0"])}
    for arm in ARMS[2:]:
        for control in ("a0", "a1"):
            out[f"{arm}_minus_{control}"] = _subtract(values[arm], values[control])
    for path in ("a2", "a5", "a5_beta0"):
        out[f"{path}_off_minus_{path}_on"] = _subtract(values[f"{path}_off"], values[f"{path}_on"])
    for setting in ("on", "off"):
        direct = values[f"a5_beta0_{setting}"]
        full = values[f"a5_{setting}"]
        independent = values[f"a2_{setting}"]
        out[f"T_{setting}"] = _subtract(direct, independent)
        out[f"R_{setting}"] = _subtract(full, direct)
        out[f"a5_{setting}_minus_a2_{setting}"] = _subtract(full, independent)
    for effect in ("T", "R"):
        out[f"{effect}_off_minus_on"] = _subtract(out[f"{effect}_off"], out[f"{effect}_on"])
    return out


def _measures(row):
    measures = {k + "_pp": 100 * row[k] for k in SCORES}
    measures.update({k: row[k] for k in COUNTS + ("tp", "fp", "fn", "tn")})
    if row.get("mixed_count_mae") is not None:
        measures["mixed_count_mae"] = row["mixed_count_mae"]
    for key in ("pure_bg_fp", "pure_change_fn"):
        for band, count in zip(("1_2", "3_8", "over_8_or_absent"), row.get(key + "_bands", [])):
            measures[f"{key}_{band}"] = count
    for region in row.get("by_k_vs_beta0", []):
        measures[f"errors_k{region['k']}"] = region["errors"]
    return measures


def comparable_timing(timing, arms=ARMS):
    """Require one shared, interleaved GPU measurement of all paths."""
    if not timing or any(arm not in timing for arm in arms):
        return False
    base = timing["a0"]
    settings = dict(mode="single", schedule="interleaved", input="synthetic_resident_rgb_pair",
                    precision="fp32", size=256, batch_size=1, warmup=50, runs=300)
    common = ("device", "hardware", "visible_devices", "torch", "threads")
    return (base["device"].startswith("cuda") and bool(base["visible_devices"])
            and all(all(timing[arm][k] == v for k, v in settings.items())
                    and all(timing[arm][k] == base[k] for k in common)
                    and 0 < timing[arm]["p50_ms"] < math.inf for arm in arms))


def decide(metrics, timing, gates, paired):
    """Use the same-path on/off comparison for attribution and separate deployment gates."""
    contrasts = _contrasts({arm: _measures(metrics[arm]) for arm in ARMS})
    measured = comparable_timing(timing)
    candidates, hypotheses = {}, {}
    for arm, reference in PURE_REFERENCE.items():
        row = metrics[arm]
        checks = {
            "f1_floor_vs_a0": contrasts[f"{arm}_minus_a0"]["f1_pp"] >= gates["baseline_f1_floor_pp"] - 1e-12,
            "f1_gain_vs_a1": row["f1"] > metrics["a1"]["f1"],
            "mixed_gain_vs_a1": row["mixed_f1"] > metrics["a1"]["mixed_f1"],
            "fewer_pure_bg_fp": row["pure_bg_fp"] < metrics[reference]["pure_bg_fp"],
            "fewer_pure_change_fn": row["pure_change_fn"] < metrics[reference]["pure_change_fn"],
        }
        reduction = 100 * (1 - timing[arm]["p50_ms"] / timing["a0"]["p50_ms"]) if measured else None
        speed_pass = reduction >= gates["min_p50_reduction_pct"] - 1e-12 if measured else None
        accuracy_pass = all(checks.values()) if paired else None
        if not paired:
            action = "investigate_pairing"
        elif not accuracy_pass:
            action = "revise_readout"
        elif not measured:
            action = "measure_latency"
        elif not speed_pass:
            action = "optimize_latency"
        else:
            action = "confirm_candidate"
        candidates[arm] = {
            "action": action, "accuracy_pass": accuracy_pass, "checks": checks,
            "pure_reference": reference,
            "speed": {"target_measurement": measured, "p50_reduction_pct": reduction,
                      "meets_target": speed_pass},
        }
        if paired:
            on = arm.removesuffix("_off") + "_on"
            bg = row["pure_bg_fp"] < metrics[on]["pure_bg_fp"]
            change = row["pure_change_fn"] < metrics[on]["pure_change_fn"]
            hypotheses[arm] = {
                "reference": on,
                "supports_extra_weight_cost": (row["f1"] > metrics[on]["f1"] and bg and change
                                               and checks["mixed_gain_vs_a1"]),
                "error_tradeoff": bg != change,
                "pure_gain_without_mixed_advantage": bg and change and not checks["mixed_gain_vs_a1"],
            }
    mechanism = None
    if paired:
        training = contrasts["T_off"]
        mechanism = {
            "off_vs_on": hypotheses,
            "prefer_independent": (training["f1_pp"] <= 0 and training["mixed_f1_pp"] <= 0
                                   and training["pure_bg_fp"] >= 0 and training["pure_change_fn"] >= 0),
            "prefer_position_over_full": contrasts["R_off"]["f1_pp"] < 0,
        }
    return {"scope": "single_seed_ablation", "paired": paired, "contrasts": contrasts,
            "mechanism": mechanism, "candidates": candidates}


def _pooled_f1(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return np.divide(200 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)


def paired_intervals(rows, seed=36, draws=10000, comparisons=_contrasts):
    """Sample original image pairs jointly before taking differences or interactions."""
    n = len(next(iter(rows.values())))
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    weights = np.vstack((np.ones(n, dtype=np.int64), weights))
    stats = {}
    for arm in rows:
        tp, fp, fn, mtp, mfp, mfn, bg, change = (weights @ np.asarray(rows[arm])).T
        stats[arm] = {"f1_pp": _pooled_f1(tp, fp, fn), "mixed_f1_pp": _pooled_f1(mtp, mfp, mfn),
                      "pure_bg_fp": bg, "pure_change_fn": change}
    contrasts = {}
    for name, fields in comparisons(stats).items():
        contrasts[name] = {
            key: {"delta": values[0].item(), "percentile_95": np.quantile(values[1:], [.025, .975]).tolist()}
            for key, values in fields.items()
        }
    return {"draws": draws, "seed": seed, "n_sources": n, "contrasts": contrasts}
