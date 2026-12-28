import json

import pytest

from tools.run2b_decision import ARMS, CANDIDATES, decide, paired_intervals

GATES = {"baseline_f1_floor_pp": -.30, "min_p50_reduction_pct": 15.}


@pytest.fixture
def screen():
    def row(f1, mixed, bg, change):
        return dict(recall=.91, precision=.92, oa=.99, f1=f1, iou=.85, kappa=.90,
                    mixed_f1=mixed, pure_bg_fp=bg, pure_change_fn=change,
                    mixed_tp=200, mixed_fp=60, mixed_fn=20, mixed_count_mae=1.25,
                    tp=2000, fp=bg + 60, fn=change + 20, tn=10000,
                    pure_bg_fp_bands=[bg - 20, 12, 8], pure_change_fn_bands=[change - 30, 20, 10],
                    by_k_vs_beta0=[{"k": 0, "errors": bg}, {"k": 4, "errors": change}])

    metrics = {
        "a0": row(.923, .62, 700, 600), "a1": row(.918, .60, 750, 650),
        "a2_on": row(.912, .74, 1300, 1000), "a5_on": row(.913, .73, 1100, 1100),
        "a5_beta0_on": row(.919, .65, 800, 800),
        "a2_off": row(.920, .70, 1000, 900), "a5_off": row(.921, .69, 900, 850),
        "a5_beta0_off": row(.922, .66, 750, 825),
    }
    timing = {arm: dict(device="cuda", hardware="RTX 5090", visible_devices="GPU-0",
                        torch="2.14", threads=4, precision="fp32", size=256, batch_size=1,
                        input="synthetic_resident_rgb_pair", mode="single", schedule="interleaved",
                        warmup=50, runs=300, p50_ms=10. if arm == "a0" else 8.5) for arm in ARMS}
    return metrics, timing


def test_full_factorial_and_readout_contrasts(screen):
    result = decide(*screen, GATES, paired=True)
    json.dumps(result, allow_nan=False)
    contrasts = result["contrasts"]
    assert contrasts["a2_off_minus_a2_on"]["f1_pp"] == pytest.approx(.8)
    assert contrasts["T_on"]["f1_pp"] == pytest.approx(.7)
    assert contrasts["R_on"]["f1_pp"] == pytest.approx(-.6)
    assert contrasts["T_off_minus_on"]["f1_pp"] == pytest.approx(-.5)
    assert contrasts["R_off_minus_on"]["f1_pp"] == pytest.approx(.5)
    assert contrasts["R_off_minus_on"]["pure_bg_fp_1_2"] == -150
    assert contrasts["T_off"]["errors_k4"] == -75
    for key, delta in contrasts["a5_off_minus_a2_off"].items():
        assert delta == pytest.approx(contrasts["T_off"][key] + contrasts["R_off"][key])
    assert set(result["candidates"]) == set(CANDIDATES)
    for entry in result["candidates"].values():
        assert entry["action"] == "confirm_candidate"
        assert entry["speed"]["p50_reduction_pct"] == pytest.approx(15.)
    mechanism = result["mechanism"]
    assert mechanism["prefer_position_over_full"] and not mechanism["prefer_independent"]
    assert mechanism["off_vs_on"]["a5_off"]["supports_extra_weight_cost"]
    # Better than full A5-off on both pure errors but not better than its own on arm.
    direct = mechanism["off_vs_on"]["a5_beta0_off"]
    assert direct["error_tradeoff"] and not direct["supports_extra_weight_cost"]


@pytest.mark.parametrize("arm,field,value,failed", [
    ("a2_off", "pure_bg_fp", 1300, "fewer_pure_bg_fp"),
    ("a5_off", "pure_change_fn", 900, "fewer_pure_change_fn"),
    ("a5_beta0_off", "pure_bg_fp", 900, "fewer_pure_bg_fp"),
    ("a5_off", "f1", .918, "f1_gain_vs_a1"),
    ("a2_off", "mixed_f1", .60, "mixed_gain_vs_a1"),
    ("a2_off", "f1", .91999999, "f1_floor_vs_a0"),
])
def test_strict_thresholds_and_path_specific_controls(screen, arm, field, value, failed):
    metrics, timing = screen
    metrics[arm][field] = value
    candidate = decide(metrics, timing, GATES, True)["candidates"][arm]
    assert not candidate["checks"][failed]
    assert candidate["action"] == "revise_readout"


def test_unpaired_preserves_measurements_but_blocks_mechanism_and_promotion(screen):
    report = decide(*screen, GATES, False)
    assert report["contrasts"]["T_off"]["pure_bg_fp"] == -250
    assert report["mechanism"] is None
    for item in report["candidates"].values():
        assert item["accuracy_pass"] is None and item["action"] == "investigate_pairing"


def test_slow_and_noncomparable_timings_are_separate(screen):
    metrics, timing = screen
    timing["a5_off"]["p50_ms"] = 8.501
    entry = decide(metrics, timing, GATES, True)["candidates"]["a5_off"]
    assert entry["accuracy_pass"] and entry["action"] == "optimize_latency"
    timing["a2_on"]["visible_devices"] = "GPU-1"
    for entry in decide(metrics, timing, GATES, True)["candidates"].values():
        assert entry["action"] == "measure_latency"
        assert entry["speed"]["meets_target"] is None


def test_paired_intervals_pool_images_and_preserve_dependence():
    rows = {arm: [[10, 0, 0, 0, 0, 0, 0, 0], [10, 15, 5, 2, 5, 3, 10, 2]] for arm in ARMS}
    rows["a5_beta0_off"] = [[10, 0, 0, 0, 0, 0, 0, 0], [15, 0, 0, 5, 0, 0, 0, 0]]
    result = paired_intervals(rows, draws=300)
    json.dumps(result, allow_nan=False)
    contrasts = result["contrasts"]
    assert result["n_sources"] == 2
    assert contrasts["a5_off_minus_a5_on"]["f1_pp"]["percentile_95"] == [0., 0.]
    training = contrasts["T_off_minus_on"]
    assert training["f1_pp"]["delta"] == pytest.approx(100 / 3)
    assert training["f1_pp"]["percentile_95"] == [0., 50.]
    assert training["pure_bg_fp"]["delta"] == -10
    assert contrasts["R_off_minus_on"]["f1_pp"]["percentile_95"] == [-50., 0.]
