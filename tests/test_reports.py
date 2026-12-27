import json

import pytest

from models.experiment import ROOT, run_path, save_json
from tools.collect_metrics import collect
from tools.summarize import COUNTS, SCORES, correction_decision, speed_decision, summarize


@pytest.fixture
def paired(tmp_path):
    plan = json.loads((ROOT / "docs/experiments/v1_quadtally/Run2_plan.json").read_text())
    plan.update(steps=100, approved=True)
    for seed in plan["seeds"]:
        for i, arm in enumerate(plan["variants"]):
            out = tmp_path / run_path(plan, arm, plan["dataset"], seed)
            settings = dict(code_commit="r1", workers=4, device="cuda", normalization={"A": [0.5]},
                            pretrained="iaild", training_pairs=5696, validation_pairs=1024,
                            variant=arm, seed=seed)
            save_json(out / "config.json", {**plan, **settings})
            scores = {**dict.fromkeys(SCORES, .90 + .001 * i),
                      **dict.fromkeys(COUNTS, 100 - i)}
            save_json(out / "summary.json", {**plan, **settings, "step": 100, "best_step": 75,
                      "parameters": 600000, "last_val": scores, "best_val": {**scores, "f1": .95}})
    return plan


def test_pairing_keeps_last_separate_and_uses_declared_budget(tmp_path, paired):
    result = summarize(paired, tmp_path)
    assert result["decision"]["action"] == "advance_to_diagnostics"
    assert result["best_val"]["candidate_minus_control"]["a2"]["f1_wins"] == 0
    delta = result["last_val"]["candidate_minus_control"]["a2"]
    assert delta["delta"]["f1_pp"]["mean"] == pytest.approx(.1)
    assert delta["f1_wins"] == 3
    assert len(list(collect(tmp_path))) == 24
    path = tmp_path / run_path(paired, "a5", paired["dataset"], 36) / "summary.json"
    row = json.loads(path.read_text())
    row["last_val"]["f1"] = .5
    save_json(path, row)
    assert summarize(paired, tmp_path)["decision"]["action"] == "stop_candidate"
    row["step"] = 75
    save_json(path, row)
    assert len(list(collect(tmp_path))) == 22
    with pytest.raises(ValueError, match="incomplete"):
        summarize(paired, tmp_path)


def test_mixed_revisions_and_wrong_seed_rejected(tmp_path, paired):
    directory = tmp_path / run_path(paired, "a2", paired["dataset"], 42)
    for name in ("config", "summary"):
        path = directory / (name + ".json")
        save_json(path, {**json.loads(path.read_text()), "code_commit": "r2"})
    with pytest.raises(ValueError, match="revisions"):
        summarize(paired, tmp_path)
    save_json(path, {**json.loads(path.read_text()), "seed": 36})
    with pytest.raises(ValueError, match="mismatch"):
        list(collect(tmp_path))


def test_correction_requires_distinct_h_and_mixed_evidence(paired):
    gate = paired["gates"]["correction"]
    base = dict(f1=.9, mixed_f1=.7, pure_bg_fp=100, pure_change_fn=50)
    point = dict(single=base, range_squared=base, exact=True, h_exact=True,
                 asymmetric=dict(f1=.91, mixed_f1=.7, pure_bg_fp=90, pure_change_fn=45),
                 h_retention=.92, mixed_tp_retention=.99)
    reports = [{"recall_pct": {"92": point}}]
    assert correction_decision(reports, gate)["action"] == "retain_correction"
    assert not correction_decision(reports, gate)["strict_h"]
    point["h_retention"] = .77
    assert correction_decision(reports, gate)["action"] == "revise_correction"
    point.update(h_retention=None, h_exact=False)
    assert correction_decision(reports, gate)["action"] == "inconclusive"


def test_timing_requires_comparable_hardware_and_formal_measurement(paired):
    base = dict(device="cpu", hardware="host", visible_devices=None, precision="fp32", size=256,
                batch_size=1, threads=4, torch="2", input="resident", mode="single", warmup=50, runs=300,
                schedule="interleaved", code_commit="r1", checkpoint="last.pth", variant="a0", p50_ms=10)
    candidate = {**base, "variant": "a5", "p50_ms": 8.5}
    assert speed_decision(base, candidate, paired["gates"])["meets_target"] is None
    base["device"] = candidate["device"] = "cuda"
    assert speed_decision(base, candidate, paired["gates"])["meets_target"] is True
    candidate["hardware"] = "other"
    with pytest.raises(ValueError, match="hardware"):
        speed_decision(base, candidate, paired["gates"])


def test_benchmark_alternates_order_and_counts_only_measured_iterations():
    import torch
    from tools.benchmark import measure
    calls = []
    paths = [({}, lambda a, b: calls.append(0)), ({}, lambda a, b: calls.append(5))]
    results = list(measure(paths, "single", torch.device("cpu"), 32, 1, 2))
    assert calls == [0, 5, 0, 5, 5, 0]
    assert all(r["runs"] == 2 and r["schedule"] == "interleaved" for r in results)


def test_paired_diagnosis_rejects_best_step_in_last_comparison(tmp_path, paired):
    reports = []
    for seed in paired["seeds"]:
        path = tmp_path / f"{seed}.json"
        reports.append(path)
        save_json(path, {**paired, "seed": seed, "variant": "a5_17", "step": 100, "a2_step": 100,
                         "split": "val", "training_commit": "r1", "alpha": .4, "range_alpha": .5,
                         "calibration": {"strength": .5}, "recall_pct": {"92": {"exact": False}}})
    result = summarize(paired, tmp_path, diagnostics=reports)
    assert result["correction"]["action"] == "inconclusive"
    assert result["calibration"][73]["strength"] == .5
    save_json(path, {**json.loads(path.read_text()), "a2_step": 75})
    with pytest.raises(ValueError, match="final-step"):
        summarize(paired, tmp_path, diagnostics=reports)
