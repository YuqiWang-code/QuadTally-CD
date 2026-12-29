import pytest

from tools.run3b_decision import ARMS, PATHS, decide, select_tau, summarize_pairs


TAUS = [0, .05, .10, .20, .40, None]


def scores():
    rows = {arm: dict(recall=.9, precision=.9, oa=.99, iou=.81, kappa=.89, f1=.9, mixed_f1=.6,
                      tp=20, fp=12, fn=12, tn=30, mixed_tp=5, mixed_fp=2, mixed_fn=2,
                      pure_bg_fp=10, pure_change_fn=10) for arm in ARMS}
    rows["a2_on"].update(mixed_f1=.8, pure_bg_fp=30, pure_change_fn=40)
    for arm in ("b1", "b2", "b3"):
        rows[arm].update(f1=.91, mixed_f1=.7, pure_bg_fp=20, pure_change_fn=25)
    return rows


def test_dev_applies_both_limits_then_f1_then_conservatism():
    metrics = scores()
    for i in range(len(TAUS)):
        metrics[f"tau_{i}"] = metrics["b2"].copy()
    metrics["tau_0"].update(f1=.97, pure_bg_fp=21)
    metrics["tau_1"].update(f1=.97, pure_change_fn=26)
    metrics["tau_2"].update(f1=.97, mixed_f1=.6999)
    metrics["tau_5"] = metrics["b0"]
    locked = select_tau(metrics, TAUS)
    assert locked["index"] == 4 and locked["tau"] == .40
    assert [r["mechanism_pass"] for r in locked["trials"]] == [False] * 3 + [True, True, False]
    metrics["tau_3"]["f1"] += .000001
    assert select_tau(metrics, TAUS)["tau"] == .20
    metrics["b0"].update(metrics["tau_3"])
    assert select_tau(metrics, TAUS)["tau"] is None


def test_dev_can_fall_back_to_unmodified_b0():
    metrics = scores()
    for i in range(len(TAUS)):
        metrics[f"tau_{i}"] = metrics["b0"]
    locked = select_tau(metrics, TAUS)
    assert locked["tau"] is None and locked["reason"] == "no_eligible_rule_keep_b0"
    assert locked["index"] == 5


def test_b3_is_the_only_candidate_and_a_failed_pairing_stops_promotion():
    metrics = scores()
    timing = {arm: dict(device="cuda", hardware="5090", visible_devices="1", torch="torch", threads=4,
                        mode="single", schedule="interleaved", input="synthetic_resident_rgb_pair",
                        precision="fp32", size=256, batch_size=1, warmup=50, runs=300,
                        p50_ms=10 if arm == "a0" else 8.5) for arm in ("a0", *PATHS)}
    report = decide(metrics, timing, False)
    assert report["next_step"] == "investigate_pairing"
    assert report["candidates"]["b3"]["accuracy_pass"] is None
    report = decide(metrics, timing, True)
    assert set(report["candidates"]) == {"b3"}
    assert set(report["controls"]) == {"b0", "b1", "b2"}
    assert report["candidates"]["b3"]["action"] == "confirm_candidate"
    timing["b3"]["p50_ms"] = 8.51
    assert decide(metrics, timing, True)["next_step"] == "optimize_latency"
    timing["b3"]["visible_devices"] = "0"
    assert decide(metrics, timing, True)["next_step"] == "measure_latency"
    metrics["b3"]["f1"] = metrics["a1"]["f1"]
    report = decide(metrics, {}, True)
    assert report["candidates"]["b3"]["action"] == "revise_accuracy"
    assert report["next_step"] == "diagnose_count_direction"
    metrics["b3"] = metrics["b0"]
    report = decide(metrics, {}, True)
    assert report["candidates"]["b3"]["action"] == "revise_tradeoff"
    assert report["next_step"] == "evaluate_a2_mid"


def test_paired_intervals_pool_sources_and_leave_identical_masks_at_zero():
    rows = {arm: [[2, 1, 0, 1, 0, 0, 1, 0], [8, 3, 2, 1, 0, 2, 3, 0]] for arm in ARMS}
    rows["b1"][0] = [2, 0, 0, 1, 0, 0, 0, 0]
    result = summarize_pairs(rows)
    assert (result["seed"], result["draws"], result["n_sources"]) == (36, 10000, 2)
    contrasts = result["contrasts"]
    assert len(contrasts) == 13
    for entry in contrasts["b3_minus_b0"].values():
        assert entry == {"delta": 0, "percentile_95": [0, 0]}
    assert contrasts["b1_minus_b0"]["f1_pp"]["delta"] == pytest.approx(2000 / 25 - 2000 / 26)
    assert contrasts["b1_minus_b0"]["pure_bg_fp"]["percentile_95"] == [-2, 0]
