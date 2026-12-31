"""Run4-B0 confirmation on paired last-step validation predictions."""

import numpy as np

from tools.run2a_source_pairs import COUNTS
from tools.run2b_decision import _pooled_f1
from tools.summarize import SCORES, stats


P, C, D, CD = "a2", "a2_c3", "a2_d", "a2_c3d"
NATIVE = ("a0", P, C, D, CD)
BASE_PAIRS = [(a, b) for a in (C, D, CD) for b in (P, "a0")]
BASE_PAIRS += [(P, "a0"), (CD, C), (CD, D), (C, D)]
PAIRS = BASE_PAIRS + [(a + "_bn", b + "_bn") for a, b in BASE_PAIRS]
PAIRS += [(arm + "_bn", arm) for arm in NATIVE]
PAIRS += [(C, "c_fixed"), (P, "a2_fixed"), (D, "a2_fixed"), (CD, "c_fixed"),
          (CD, "cd_no_c"), (CD, "cd_off"), ("d_off", P), ("cd_no_d", C)]
PAIRS += [(arm, ref) for arm, prefix, off in ((D, "d", "d_off"), (CD, "cd", "cd_no_d"))
          for ref in (off, prefix + "_fixed", prefix + "_no_affinity", prefix + "_uniform")]


def _contrasts(scores):
    for a, b in PAIRS:
        yield f"{a}_minus_{b}", scores[a] - scores[b]
    for name, (cd, c, d, p) in {
        "interaction": (CD, C, D, P),
        "bn_interaction": (CD + "_bn", C + "_bn", D + "_bn", P + "_bn"),
        "within_cd_interaction": (CD, "cd_no_d", "cd_no_c", "cd_off"),
    }.items():
        yield name, (scores[cd] - scores[c]) - (scores[d] - scores[p])


def _summary(values, n):
    """Rows are seeds. Columns hold observed, leave-one-out and bootstrap values."""
    avg = values.mean(axis=0)
    leave = avg[1:n + 1]
    return {**stats(values[:, 0].tolist()),
            "positive_seeds": int((values[:, 0] > 0).sum()),
            "leave_one_out": [float(leave.min()), float(leave.max())],
            "percentile_95": np.quantile(avg[n + 1:], [.025, .975]).tolist()}


def _source_regressions(f1, seeds):
    """Count sources on which the combination trails both separately trained branches."""
    result = {}
    for name, suffix in (("native", ""), ("recalibrated", "_bn")):
        cd, c, d = (f1[arm + suffix] for arm in (CD, C, D))
        losses = (cd < c) & (cd < d)
        result[name] = {
            "per_seed": dict(zip(seeds, losses.sum(axis=1).tolist())),
            "both_replication_seeds": int(losses[1:].all(axis=0).sum()),
            "at_least_two_seeds": int((losses.sum(axis=0) >= 2).sum()),
        }
    return result


def _paired(metrics, rows, seeds, bootstrap):
    """Reuse source multiplicities across all seeds and arms, then average paired effects."""
    n = len(rows[seeds[0]][P])
    rng = np.random.default_rng(bootstrap["seed"])
    weights = rng.multinomial(n, np.full(n, 1 / n), size=bootstrap["draws"])
    weights = np.vstack((np.ones(n, dtype=np.int64), 1 - np.eye(n, dtype=np.int64), weights))
    scores, summaries, source_f1 = {}, {}, {}
    labels = None
    for arm in sorted({a for pair in PAIRS for a in pair}):
        counts = np.array([rows[s][arm] for s in seeds], dtype=np.int64)
        expected = [[metrics[s][arm][k] for k in COUNTS] for s in seeds]
        if counts.shape != (len(seeds), n, len(COUNTS)) or counts.sum(axis=1).tolist() != expected:
            raise ValueError(f"{arm}: source totals disagree with validation")
        truth = counts[:, :, [0, 3]] + counts[:, :, [2, 5]]
        if labels is None:
            labels = truth[0]
        if not np.all(truth == labels):
            raise ValueError(f"{arm}: change labels differ by source")
        source_f1[arm] = _pooled_f1(*counts[:, :, :3].transpose(2, 0, 1))
        tp, fp, fn, mtp, mfp, mfn, bg, change = (weights @ counts).transpose(2, 0, 1)
        scores[arm] = np.stack((_pooled_f1(tp, fp, fn), _pooled_f1(mtp, mfp, mfn), bg, change))
        summaries[arm] = {key: stats([metrics[s][arm][key] for s in seeds])
                          for key in SCORES + ("pure_bg_fp", "pure_change_fn")}
        summaries[arm]["pure_bg_fp_p95_by_seed"] = dict(zip(
            seeds, np.quantile(counts[:, :, 6], .95, axis=1).tolist()))

    contrasts = {}
    for name, measures in _contrasts(scores):
        contrasts[name] = {}
        for field, values in zip(("f1_pp", "mixed_f1_pp", "pure_bg_fp", "pure_change_fn"), measures):
            leave = values[:, 1:n + 1]
            contrasts[name][field] = {
                "per_seed": dict(zip(seeds, values[:, 0].tolist())),
                **_summary(values, n),
                "replication": _summary(values[1:], n),
                "leave_one_out_by_seed": {s: [float(v.min()), float(v.max())] for s, v in zip(seeds, leave)},
            }
    return summaries, contrasts, _source_regressions(source_f1, seeds)


def _mechanism(arms):
    """Apply Run4-A's component checks within one seed without reselecting C."""
    def beats(arm, ref):
        return arms[arm]["f1"] > arms[ref]["f1"]

    def context(arm, ref):
        def pure(a):
            return arms[a]["pure_bg_fp"] + arms[a]["pure_change_fn"]
        return (beats(arm, ref) and arms[arm]["whole_errors"] < arms[ref]["whole_errors"]
                and pure(arm) < pure(ref))

    def detail(arm, parent, fixed, prefix):
        edits = arms[arm]["vs_detail_off"]
        off = edits["reference"]
        checks = {
            "beats_parent": beats(arm, parent), "beats_parent_fixed": beats(arm, fixed),
            "beats_off": beats(arm, off), "beats_fixed": beats(arm, prefix + "_fixed"),
            "beats_no_affinity": beats(arm, prefix + "_no_affinity"),
            "beats_uniform": beats(arm, prefix + "_uniform"),
            "preserves_mixed": arms[arm]["mixed_f1"] >= arms[parent]["mixed_f1"],
            "new_net_correct": edits["fixed_untouched_net_corrected"] > 0,
        }
        rank = edits["rank_at_u_net_tp"] > 0 and edits["rank_at_z_net_tp"] > 0
        boundary = arms[arm]["pure_band_1_2_errors"] < arms[off]["pure_band_1_2_errors"]
        return {**checks, "improves_localization": rank, "fewer_boundary_errors": boundary,
                "supported": all(checks.values()) and (rank or boundary)}

    return {"context_vs_parent": context(C, P), "context_vs_detail": context(CD, D),
            "context_in_combo": context(CD, "cd_no_c"),
            "detail": detail(D, P, "a2_fixed", "d"),
            "detail_in_combo": detail(CD, C, "c_fixed", "cd")}


def decide(metrics, rows, plan):
    """Gate on native last-step F1. Recalibration and frozen branches are diagnostic only."""
    original = plan["reference"]["seed"]
    seeds = [original, *plan["seeds"]]
    if seeds != plan["confirmation_seeds"] or set(metrics) != set(seeds) or set(rows) != set(seeds):
        raise ValueError("Expected all paired Run4-A and Run4-B0 seeds")
    summaries, contrasts, source_losses = _paired(metrics, rows, seeds, plan["bootstrap"])

    def consistent(arm, ref):
        effect = contrasts[f"{arm}_minus_{ref}"]["f1_pp"]
        return effect["mean"] > 0 and effect["positive_seeds"] >= plan["gates"]["min_paired_wins"]

    confirmed = {arm: consistent(arm, P) and consistent(arm, "a0") for arm in (C, D, CD)}
    return {
        "scope": "paired_validation_last", "seeds": seeds,
        "selection_seed": original, "replication_seeds": plan["seeds"],
        "bootstrap": {**plan["bootstrap"], "n_sources": len(rows[original][P]),
                      "scope": "paired_sources_conditional_on_seeds_and_selected_c3"},
        "metrics": summaries, "contrasts": contrasts, "confirmed": confirmed,
        "sources_cd_below_both": source_losses,
        "combo_beats_controls": all(consistent(CD, ref) for ref in (C, D, "c_fixed")),
        "mechanism": {"per_seed": {s: _mechanism(metrics[s]) for s in seeds},
                      "modulation_vs_add": "not_retested", "e3_vs_e4_e5": "not_retested"},
        "action": "advance_c3" if confirmed[C] else "review_semantics",
    }
