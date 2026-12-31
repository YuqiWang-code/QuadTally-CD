import json

import numpy as np
import pytest

from tools.run4b0_decision import C, CD, D, PAIRS, decide
from tools.run4b0_plan import PLAN, read
from tools.run2a_source_pairs import COUNTS


def example():
    plan = read(PLAN)
    plan["bootstrap"]["draws"] = 100
    rows, metrics = {}, {}
    for i, seed in enumerate(plan["confirmation_seeds"]):
        rows[seed], metrics[seed] = {}, {}
        for arm in {a for pair in PAIRS for a in pair}:
            fp = {"a0": 11, C: (1, 9, 10)[i], D: (1, 11, 11)[i],
                  CD: 8, C + "_bn": 90, D + "_bn": 0}.get(arm, 10)
            counts = [[7, fp, 3, 1, 0, 1, fp, 2], [39, 3, 1, 1, 1, 1, 2, 0]]
            rows[seed][arm] = counts
            total = dict(zip(COUNTS, np.sum(counts, axis=0).tolist()))
            record = dict(total, recall=.92, precision=46 / (46 + fp + 3),
                          oa=1 - (fp + 7) / 2000, iou=46 / (53 + fp), kappa=.82,
                          f1=92 / (99 + fp), mixed_f1=4 / 7, whole_errors=4, pure_band_1_2_errors=2)
            if arm in (D, CD):
                record["vs_detail_off"] = dict(reference="d_off" if arm == D else "cd_no_d",
                                                fixed_untouched_net_corrected=1,
                                                rank_at_u_net_tp=2, rank_at_z_net_tp=1)
            metrics[seed][arm] = record
    return metrics, rows, plan


def test_requires_two_strict_paired_wins_and_positive_mean_against_both_controls():
    metrics, rows, plan = example()
    result = decide(metrics, rows, plan)
    json.dumps(result, allow_nan=False)
    assert result["confirmed"] == {C: True, D: False, CD: True}
    assert result["action"] == "advance_c3"
    contrasts = result["contrasts"]
    assert contrasts["a2_c3_minus_a2"]["f1_pp"]["replication"]["positive_seeds"] == 1
    assert contrasts["a2_d_minus_a2"]["f1_pp"]["mean"] > 0
    assert contrasts["a2_d_bn_minus_a2_bn"]["f1_pp"]["positive_seeds"] == 3
    assert not result["mechanism"]["per_seed"][36]["detail_in_combo"]["supported"]
    assert result["mechanism"]["modulation_vs_add"] == "not_retested"

    # A single large loss can outweigh two paired wins.
    rows[73][C] = rows[73][C + "_bn"]
    metrics[73][C] = metrics[73][C + "_bn"]
    result = decide(metrics, rows, plan)
    assert result["contrasts"]["a2_c3_minus_a0"]["f1_pp"]["positive_seeds"] == 2
    assert not result["confirmed"][C] and result["action"] == "review_semantics"


def test_shared_draws_and_leave_one_out_repool_before_averaging_seeds():
    metrics, rows, plan = example()
    effects = decide(metrics, rows, plan)["contrasts"]
    pair = effects["a2_c3_minus_a2"]["f1_pp"]
    weights = np.random.default_rng(36).multinomial(2, [.5, .5], size=100)

    def differences(w):
        def f1(seed, arm):
            tp, fp, fn = (w @ np.array(rows[seed][arm]))[:3]
            return 200 * tp / (2 * tp + fp + fn)
        return np.array([f1(s, C) - f1(s, "a2") for s in (36, 42, 73)])

    obs = differences([1, 1])
    draws = np.array([differences(w) for w in weights])
    assert pair["std"] == pytest.approx(obs.std(ddof=1))
    assert pair["replication"]["mean"] == pytest.approx(obs[1:].mean())
    assert pair["leave_one_out"] == pytest.approx([0, differences([1, 0]).mean()])
    assert pair["percentile_95"] == pytest.approx(np.quantile(draws.mean(axis=1), [.025, .975]))
    assert pair["replication"]["percentile_95"] == pytest.approx(
        np.quantile(draws[:, 1:].mean(axis=1), [.025, .975]))
    assert effects["interaction"]["pure_bg_fp"]["per_seed"] == {36: 16, 42: -2, 73: -3}
    assert effects["within_cd_interaction"]["pure_bg_fp"]["mean"] == -2
    assert effects["bn_interaction"]["pure_bg_fp"]["mean"] == -70


def test_distinguish_shared_source_decline_from_changes_in_pooled_f1():
    metrics, rows, plan = example()
    for seed in plan["seeds"]:
        rows[seed][CD] = rows[seed][C + "_bn"]
        metrics[seed][CD] = {**metrics[seed][CD], **metrics[seed][C + "_bn"]}
    losses = decide(metrics, rows, plan)["sources_cd_below_both"]
    assert losses["native"]["both_replication_seeds"] == 1
    assert losses["recalibrated"]["both_replication_seeds"] == 0


def test_reject_incomplete_or_misaligned_pairing():
    metrics, rows, plan = example()
    with pytest.raises(ValueError, match="seeds"):
        decide(metrics, {42: rows[42], 73: rows[73]}, plan)
    rows[73][D].reverse()
    with pytest.raises(ValueError, match="labels"):
        decide(metrics, rows, plan)
    rows[73][D][0][1] += 1
    with pytest.raises(ValueError, match="totals"):
        decide(metrics, rows, plan)
