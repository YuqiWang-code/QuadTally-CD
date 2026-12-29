import pytest

from tools.run3c_decision import ARMS, TIMED, comparisons, decide, summarize_pairs


def scores():
    rows = {arm: dict(recall=.9, precision=.9, oa=.99, iou=.81, kappa=.89, f1=.9, mixed_f1=.6,
                      tp=20, fp=12, fn=12, tn=30, mixed_tp=5, mixed_fp=2, mixed_fn=2,
                      pure_bg_fp=10, pure_change_fn=10) for arm in ARMS}
    rows["a2_on"].update(mixed_f1=.8, pure_bg_fp=30, pure_change_fn=40)
    for arm in ("mid_b0", "mid_b1"):
        rows[arm].update(f1=.91, mixed_f1=.7, pure_bg_fp=20, pure_change_fn=25)
    return rows


def timings():
    return {arm: dict(device="cuda", hardware="5090", visible_devices="1", torch="torch", threads=4,
                      mode="single", schedule="interleaved", input="synthetic_resident_rgb_pair",
                      precision="fp32", size=256, batch_size=1, warmup=50, runs=300,
                      p50_ms=10 if arm == "a0" else 8.5) for arm in TIMED}


def test_secondary_does_not_replace_a_failed_primary():
    metrics = scores()
    metrics["mid_b0"]["pure_change_fn"] += 1
    report = decide(metrics, timings(), True)
    assert (report["primary"], report["secondary"]) == ("mid_b0", "mid_b1")
    primary, secondary = (report["candidates"][key] for key in ("mid_b0", "mid_b1"))
    assert primary["action"] == "revise_tradeoff"
    assert primary["next_step"] == report["next_step"] == "study_boundary_costs"
    assert secondary["action"] == "confirm_candidate" and secondary["next_step"] == "confirm_seeds_42_73"
    metrics["mid_b0"].update(metrics["mid_b1"])
    metrics["mid_b1"]["f1"] = metrics["a1"]["f1"]
    report = decide(metrics, timings(), True)
    assert report["candidates"]["mid_b1"]["action"] == "revise_accuracy"
    assert report["next_step"] == "confirm_seeds_42_73"


def test_pairing_and_timing_gates():
    metrics, timing = scores(), timings()
    for result in decide(metrics, timing, False)["candidates"].values():
        assert result["accuracy_pass"] is None and result["action"] == "investigate_pairing"
    assert decide(metrics, {}, True)["next_step"] == "measure_latency"
    timing["mid_b1"]["p50_ms"] = 8.51
    assert decide(metrics, timing, True)["candidates"]["mid_b1"]["action"] == "optimize_latency"
    timing["low_b0"]["visible_devices"] = "0"
    assert decide(metrics, timing, True)["next_step"] == "measure_latency"
    metrics["a0"]["f1"] = .913
    assert decide(metrics, {}, True)["next_step"] == "measure_latency"
    metrics["a0"]["f1"] += .00001
    assert decide(metrics, {}, True)["candidates"]["mid_b0"]["action"] == "revise_accuracy"


def test_readout_interaction_is_mid_minus_low_on_each_joint_draw():
    values = {arm: {"metric": i} for i, arm in enumerate(ARMS)}
    values["mid_b1"]["metric"] += 2
    contrasts = comparisons(values)
    expected = {f"mid_{rule}_minus_{ref}" for rule in ("b0", "b1")
                for ref in ("a0", "a1", "a2_on", "a2_off", "a5_beta0_on", f"low_{rule}")}
    assert set(contrasts) == expected | {"mid_b1_minus_mid_b0", "low_b1_minus_low_b0", "readout_mid_minus_low"}
    assert contrasts["readout_mid_minus_low"]["metric"] == 2

    rows = {arm: [[2, 1, 0, 1, 0, 0, 1, 0], [8, 3, 2, 1, 0, 2, 3, 0]] for arm in ARMS}
    rows["mid_b1"][0] = [2, 0, 0, 1, 0, 0, 0, 0]
    rows["low_b1"][0] = [2, 2, 0, 1, 0, 0, 2, 0]
    result = summarize_pairs(rows)
    assert (result["draws"], result["seed"]) == (10000, 36)
    interaction = result["contrasts"]["readout_mid_minus_low"]
    assert interaction["f1_pp"]["delta"] == pytest.approx(2000 / 25 - 2000 / 27)
    assert interaction["pure_bg_fp"] == {"delta": -2, "percentile_95": [-4, 0]}
