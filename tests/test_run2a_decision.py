import json

import pytest

from tools.run2a_decision import ARMS, CANDIDATES, decide

GATES = {"baseline_f1_floor_pp": -.30, "min_p50_reduction_pct": 15.,
         "blend_f1_floor_pp": -.10, "blend_min_mixed_gain_pp": 1.}


@pytest.fixture
def screen():
    def metrics(f1, mixed, errors):
        return dict(recall=.91, precision=.92, oa=.99, f1=f1, iou=.85, kappa=.90,
                    mixed_f1=mixed, pure_bg_fp=errors, pure_change_fn=errors,
                    mixed_tp=200, mixed_fp=60, mixed_fn=20,
                    tp=2000, fp=errors + 60, fn=errors + 20, tn=10000)

    rows = {"a0": metrics(.923, .62, 700), "a1": metrics(.918, .60, 750),
            "a2": metrics(.913, .735, 1000), "a5": metrics(.921, .74, 900),
            "a5_beta0": metrics(.921, .65, 800), "a5_lambda": metrics(.920, .66, 810),
            "a5_gate": metrics(.920, .67, 820)}
    timing = {arm: dict(device="cuda", hardware="RTX 5090", visible_devices="GPU-test",
                        torch="2.14", threads=4, precision="fp32", size=256, batch_size=1,
                        input="synthetic_resident_rgb_pair", mode="single", schedule="interleaved",
                        warmup=50, runs=300, p50_ms=10. if arm == "a0" else 8.5) for arm in ARMS}
    return rows, timing


def test_single_seed_inclusive_floors_and_complete_deltas(screen):
    report = decide(*screen, GATES)
    json.dumps(report, allow_nan=False)
    assert report["scope"] == "single_seed_screen"
    assert set(report["candidates"]) == set(CANDIDATES)
    for arm, row in report["candidates"].items():
        assert row["action"] == "confirm_candidate"
        assert row["speed"]["p50_reduction_pct"] == pytest.approx(15.)
        assert set(row["delta_vs"]) == set(ARMS) - {arm}
    full = report["candidates"]["a5"]
    assert full["pure_reference"] == "a2"
    assert full["delta_vs"]["a2"]["pure_bg_fp"] == -100
    blend = report["candidates"]["a5_lambda"]
    assert blend["pure_reference"] == "a5"
    assert blend["delta_vs"]["a0"]["f1_pp"] == pytest.approx(-.30)
    assert blend["delta_vs"]["a5_beta0"]["mixed_f1_pp"] == pytest.approx(1.)


@pytest.mark.parametrize("arm,field,value,failed", [
    ("a5", "pure_bg_fp", 1000, "fewer_pure_bg_fp"),
    ("a5_beta0", "pure_change_fn", 900, "fewer_pure_change_fn"),
    ("a5_beta0", "mixed_f1", .60, "mixed_gain_vs_a1"),
    ("a5", "f1", .918, "f1_gain_vs_a1"),
    ("a5_lambda", "f1", .919999, "f1_floor_vs_beta0"),
    ("a5_lambda", "mixed_f1", .659999, "mixed_gain_vs_beta0"),
    ("a5_gate", "mixed_f1", .66, "mixed_gain_vs_lambda"),
    ("a5_gate", "f1", .919999, "f1_preserved_vs_lambda"),
])
def test_strict_comparisons_and_unrounded_scores(screen, arm, field, value, failed):
    metrics, timing = screen
    metrics[arm][field] = value
    row = decide(metrics, timing, GATES)["candidates"][arm]
    assert not row["checks"][failed]
    assert row["action"] == "revise_readout"


def test_latency_is_separate_from_accuracy(screen):
    metrics, timing = screen
    timing["a5_beta0"]["p50_ms"] = 8.501
    direct = decide(metrics, timing, GATES)["candidates"]["a5_beta0"]
    assert direct["accuracy_pass"] and not direct["speed"]["meets_target"]
    assert direct["action"] == "optimize_latency"


@pytest.mark.parametrize("field,value", [
    ("device", "cpu"), ("runs", 299), ("schedule", "sequential"), ("size", 128),
    ("precision", "fp16"), ("batch_size", 2), ("warmup", 49), ("visible_devices", "GPU-other"),
])
def test_noncomparable_benchmarks_do_not_change_accuracy(screen, field, value):
    metrics, timing = screen
    for name, row in timing.items():
        if field != "visible_devices" or name == "a5_gate":
            row[field] = value
    gate = decide(metrics, timing, GATES)["candidates"]["a5_gate"]
    assert gate["accuracy_pass"] and gate["action"] == "measure_latency"
    assert gate["speed"]["meets_target"] is None
