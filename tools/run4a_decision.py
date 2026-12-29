"""Distinguish single-seed screening, mechanism evidence and historical comparisons."""

from tools.run2b_decision import paired_intervals
from tools.run4a_plan import CONTEXTS
from tools.summarize import COUNTS, SCORES


def comparisons(chosen):
    cd = chosen + "d"
    pairs = [(arm, "a2") for arm in ("a0", *CONTEXTS, "a2_d", cd, "a2_fixed")]
    pairs.extend((arm, "a0") for arm in (*CONTEXTS, "a2_d", cd))
    pairs += [("a2_c2", "a2_c1"), ("a2_c3", "a2_c2"), ("a2_d", "a2_fixed"),
              ("a2_d", "d_off"), ("a2_d", "d_no_affinity"), ("c_fixed", chosen),
              ("a2_d", "d_fixed"), ("a2_d", "d_uniform"), (cd, "cd_fixed"), (cd, "cd_uniform")]
    pairs.extend((cd, ref) for ref in (chosen, "a2_d", "c_fixed", "a2_fixed", "cd_no_c",
                                       "cd_no_d", "cd_off", "cd_no_affinity"))
    return pairs


def difference(a, b):
    return {**{k + "_pp": 100 * (a[k] - b[k]) for k in SCORES},
            **{k: a[k] - b[k] for k in COUNTS}}


def intervals(rows, pairs, bootstrap, chosen=None):
    def contrast(stats):
        def diff(a, b):
            return {k: stats[a][k] - stats[b][k] for k in stats[a]}
        result = {f"{a}_minus_{b}": diff(a, b) for a, b in pairs}
        if chosen:
            # Lock the trained combination throughout resampling. No counterfactual
            # outcomes exist for either of the two untrained combinations.
            cd, d = diff(chosen + "d", chosen), diff("a2_d", "a2")
            result["interaction"] = {k: cd[k] - d[k] for k in cd}
        return result
    return paired_intervals(rows, comparisons=contrast, seed=bootstrap["seed"], draws=bootstrap["draws"])


def decide(metrics, parameters, chosen, gates, paired):
    """Choose the next experiment. No validation outcome certifies test targets."""
    cd = chosen + "d"
    pairs = comparisons(chosen)
    result = {"scope": "single_seed_validation", "paired": paired, "selected_combo": cd,
              "contrasts": {f"{a}_minus_{b}": difference(metrics[a], metrics[b]) for a, b in pairs}}
    if not paired:
        return {**result, "action": "investigate_pairing"}

    def f1(arm):
        return metrics[arm]["f1"]

    def pure(arm):
        return metrics[arm]["pure_bg_fp"] + metrics[arm]["pure_change_fn"]

    def detail_evidence(arm, parent, fixed, prefix):
        edits = metrics[arm]["vs_detail_off"]
        ref = edits["reference"]
        return {
            "beats_retrained_base": f1(arm) > f1(parent),
            "beats_fixed": f1(arm) > f1(fixed),
            "beats_detail_off": f1(arm) > f1(ref),
            "beats_no_affinity": f1(arm) > f1(prefix + "_no_affinity"),
            "beats_matched_fixed": f1(arm) > f1(prefix + "_fixed"),
            "beats_uniform": f1(arm) > f1(prefix + "_uniform"),
            "preserves_mixed": metrics[arm]["mixed_f1"] >= metrics[parent]["mixed_f1"],
            "new_net_correct": edits["fixed_untouched_net_corrected"] > 0,
            "improves_localization": edits["rank_at_z_net_tp"] > 0 and edits["rank_at_u_net_tp"] > 0,
            "fewer_boundary_errors": metrics[arm]["pure_band_1_2_errors"] < metrics[ref]["pure_band_1_2_errors"],
        }

    d = detail_evidence("a2_d", "a2", "a2_fixed", "d")
    joint = detail_evidence(cd, chosen, "c_fixed", "cd")

    def detail_supported(e):
        return (e["beats_retrained_base"] and e["beats_fixed"] and e["beats_detail_off"] and e["beats_no_affinity"]
                and e["beats_matched_fixed"] and e["beats_uniform"] and e["preserves_mixed"]
                and e["new_net_correct"] and (e["improves_localization"] or e["fewer_boundary_errors"]))

    def context_supported(arm, ref):
        return (metrics[arm]["whole_errors"] < metrics[ref]["whole_errors"]
                and pure(arm) < pure(ref) and f1(arm) > f1(ref))

    mechanism = {
        "context_vs_parent": context_supported(chosen, "a2"),
        "context_vs_detail": context_supported(cd, "a2_d"),
        "context_in_combo": context_supported(cd, "cd_no_c"),
        "modulation_vs_add": f1("a2_c2") > f1("a2_c1"),
        "e3_vs_e4_e5": f1("a2_c3") > f1("a2_c2"),
        "detail": d, "detail_in_combo": joint,
    }
    c_supported = (chosen != "a2_c1" and mechanism["context_vs_parent"]
                   and mechanism["modulation_vs_add"]
                   and (chosen != "a2_c3" or mechanism["e3_vs_e4_e5"]))
    mechanism["both_supported_in_screen"] = (c_supported and mechanism["context_in_combo"]
                                              and mechanism["context_vs_detail"]
                                              and detail_supported(d) and detail_supported(joint))
    threshold = gates["min_gain_vs_a2_pp"]
    limit = gates["max_parameters_exclusive"]

    def worth_confirming(arm):
        return (parameters[arm] < limit and 100 * (f1(arm) - f1("a2")) >= threshold - 1e-12
                and f1(arm) > max(f1("a0"), f1("a2_fixed")))
    singles = sorted((arm for arm in (chosen, "a2_d") if worth_confirming(arm)),
                     key=lambda arm: (-f1(arm), parameters[arm]))
    combo_win = worth_confirming(cd) and f1(cd) > max(f1(chosen), f1("a2_d"), f1("c_fixed"))
    if combo_win:
        action = "confirm_combo" if mechanism["both_supported_in_screen"] else "confirm_performance_only"
    elif singles:
        action = "confirm_single"
    else:
        action = "revise"
    return {**result, "action": action, "mechanism": mechanism,
            "singles_to_confirm": singles, "combo_performance_passed": combo_win,
            "primary_gain_pp": 100 * (f1(cd) - f1("a2")),
            "interaction_pp": 100 * (f1(cd) - f1(chosen) - f1("a2_d") + f1("a2"))}
