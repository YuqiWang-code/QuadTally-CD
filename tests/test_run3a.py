import json

import pytest
import torch

from models import train
from models.experiment import run_path
from models.innovations.run3a import center_correction
from test_training import tiny_run
from tools import screen_run2a, screen_run2b, screen_run3a, screen_run3b, screen_run3c
from tools.collect_metrics import collect
from tools.run3a_decision import ARMS, CANDIDATES, decide
from tools.run3a_ranking import cell_counts


def test_ranking_separates_position_and_count():
    truth = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 1]], dtype=torch.bool)
    logits = torch.tensor([[-1., -2., -3., -4.], [3., -1., 2., -2.], [1., 1., 1., 1.]])
    totals, selected = cell_counts(logits, truth)
    assert totals.tolist() == [[1, 1, 1, 0, 1], [1, 1, 0, 1, 0], [1, 2, 0, 0, 1]]
    assert selected[2].tolist() == [True, True, True, False]
    assert torch.equal(cell_counts(logits + 5, truth)[1], selected)


def test_center_preserves_logit_mean_and_relative_position():
    u = torch.randn(3, 4, 6, 7)
    z = torch.randn_like(u)
    centered = center_correction(u, z)
    torch.testing.assert_close(centered.mean(1), u.mean(1))
    torch.testing.assert_close(centered - centered[:, :1], z - z[:, :1])
    torch.testing.assert_close(center_correction(u, u + 3), u)


def test_registered_low_dose():
    plan = screen_run3a.read(screen_run3a.PLAN)
    assert (plan["steps"], plan["mixed_after"], plan["mixed_weight"]) == (49500, 9900, 0.01)
    assert plan["variants"] == ["a2", "a5"] and plan["seeds"] == [36]
    assert plan["gpu"] == 0 and plan["paired_init"] and plan["deterministic"]


def test_three_phase_screen(tmp_path, monkeypatch):
    args = tiny_run(tmp_path)
    args.seed = 36
    params = args.output_root, args.checkpoint_root, args.data_root, torch.device("cpu")
    phases = (screen_run2a, screen_run2b, screen_run3a)
    weights = []
    batch = train.train_batch

    def trace(*inputs):
        weights.append(inputs[-1])
        return batch(*inputs)

    monkeypatch.setattr(train, "train_batch", trace)
    for phase, rev in zip(phases, ("first", "second", "third")):
        plan = screen_run3a.read(phase.PLAN)
        plan.update(steps=4, warmup=1, eval_every=1, batch_size=2, save_every=1,
                    mixed_after=4 if phase is screen_run2b else 2,
                    benchmark={"size": 32, "warmup": 1, "runs": 2})
        if phase is screen_run2b:
            plan["reference"].update(code_commit="first", mixed_after=2)
        if phase is screen_run3a:
            plan.update(reference={"Run2-A": "first", "Run2-B": "second"}, bootstrap={"draws": 50, "seed": 36})
            with pytest.raises(ValueError, match="Unpaired"):
                phase.check_reference(dict(plan, mixed_weight=.1), *params[:2])
        monkeypatch.setattr(train, "code_commit", lambda: rev)
        monkeypatch.setattr(phase, "code_commit", lambda: rev)
        args.plan.write_text(json.dumps(plan))
        for arm in plan["variants"]:
            args.variant = arm
            weights.clear()
            train.train(args)
            if phase is screen_run3a:
                assert weights == [0, 0, .01, .01]
        if phase is screen_run3a:
            monkeypatch.setattr(phase, "code_commit", lambda: "evaluation")
            report = phase.screen(plan, *params, training_commit=rev, screen_gpu=1)
            assert report["code_commit"] == "evaluation" and report["training_commit"] == "third"
            assert report["training_gpu"] == report["plan"]["gpu"] == 0
        else:
            report = phase.screen(plan, *params)
    assert len(report["training"]) == 8
    assert report["pairing"]["passed"]
    assert set(report["metrics"]) == set(report["timing"]) == set(ARMS)
    assert report["metrics"]["a5_on"]["mixed_hits_vs_on"]["kept"] == report["metrics"]["a5_on"]["mixed_tp"]
    for name, fields in report["source_pairs"]["contrasts"].items():
        for field, result in fields.items():
            assert result["delta"] == pytest.approx(report["decision"]["contrasts"][name][field])
    # Reuse the same six trained checkpoints and the independent evaluation revision.
    frozen = screen_run3b.read(screen_run3b.PLAN)
    frozen.update(steps=4, batch_size=2, benchmark=plan["benchmark"],
                  reference={**plan["reference"], "Run3-A": "third", "screen": "evaluation"})
    frozen["fit"]["max_iter"] = 3
    monkeypatch.setattr(screen_run3b, "code_commit", lambda: "readout")
    phases_seen = []
    result = screen_run3b.screen(frozen, *params, mark=phases_seen.append)
    assert phases_seen == ["references", "fit", "dev", "val", "paired_bootstrap", "timing"]
    assert result["pairing"]["passed"]
    assert result["metrics"]["b0"]["tp"] == report["metrics"]["a2_low"]["tp"]
    assert len(result["selection"]["trials"]) == 6 and len(result["metrics"]) == 9
    assert len(result["source_pairs"]["contrasts"]) == 13
    assert not set(result["selection"]["dev_sources"]) & set(result["selection"]["fit_sources"])
    assert set(result["timing"]) == {"a0", "b0", "b1", "b2", "b3"}
    records = [r for r in collect(args.output_root) if r[5] == "frozen"]
    assert [r[3] for r in records] == frozen["paths"]
    assert records[2][-1] == records[0][-1] + 85
    assert all(r[6] == frozen["steps"] and r[10] == result["metrics"][r[3]]["f1"] for r in records)
    phases_seen.clear()
    resumed = screen_run3b.screen(frozen, *params, mark=phases_seen.append)
    assert phases_seen == ["references", "val", "paired_bootstrap", "timing"]
    assert resumed["metrics"] == result["metrics"] and resumed["selection"] == result["selection"]
    result["source_pairs"]["counts_by_source"]["b0"][0][0] += 1
    replay = screen_run3b.pairing(report, result["metrics"], result["source_pairs"]["counts_by_source"],
                                 result["source_pairs"]["sources"])
    assert not replay["passed"] and replay["source_count_mismatches"] == ["b0"]
    mid = screen_run3c.read(screen_run3c.PLAN)
    mid.update(steps=4, warmup=1, eval_every=1, batch_size=2, save_every=1, mixed_after=2,
               benchmark=plan["benchmark"], reference={**frozen["reference"], "Run3-B": "readout"})
    with pytest.raises(ValueError, match="0.03"):
        screen_run3c.check_reference(dict(mid, mixed_weight=.01), *params[:2])
    monkeypatch.setattr(train, "code_commit", lambda: "mid")
    monkeypatch.setattr(screen_run3c, "code_commit", lambda: "mid")
    args.plan.write_text(json.dumps(mid))
    args.variant = "a2"
    weights.clear()
    train.train(args)
    assert weights == [0, 0, .03, .03]
    current = screen_run3c.screen(mid, *params)
    assert current["pairing"]["passed"] and len(current["pairing"]["pre_intervention"]) == 2
    assert len(current["metrics"]) == 9 and len(current["source_pairs"]["contrasts"]) == 15
    for name in ("b0", "b1"):
        assert current["metrics"]["low_" + name]["f1"] == resumed["metrics"][name]["f1"]
    assert current["metrics"]["mid_b0"]["f1"] == current["training"]["a2_mid"]["last_val"]["f1"]
    extra = [r for r in collect(args.output_root) if r[1].startswith("Run3-C")]
    assert [(r[3], r[5]) for r in extra] == [("a2", "best"), ("a2", "last"), ("mid_b1", "frozen")]
    assert extra[-1][10] == current["metrics"]["mid_b1"]["f1"]
    rows = current["source_pairs"]["counts_by_source"]
    rows["low_b1"][0][0] += 1
    drift = screen_run3c.pairing(mid, args.output_root, resumed, report, current["training"]["a2_mid"],
                                 current["metrics"], rows, current["source_pairs"]["sources"])
    assert not drift["passed"] and drift["source_count_mismatches"] == ["low_b1"]
    args.variant = "a5"
    args.resume = "auto"
    args.plan.write_text(json.dumps(dict(plan, mixed_weight=0.1)))
    with pytest.raises(ValueError, match="mixed_weight"):
        train.train(args)
    archive = screen_run3a.check_reference(plan, *params[:2])
    archive["source_pairs"]["counts_by_source"]["a5_beta0_on"][0][0] += 1
    csv = args.output_root / run_path(plan, "a2", plan["dataset"], 36) / "train_log.csv"
    lines = csv.read_text().splitlines()
    csv.write_text("\n".join([lines[0], *lines[2:]]) + "\n")
    result = screen_run3a.pairing(plan, archive, args.output_root, report["training"], report["metrics"],
                                  report["source_pairs"]["counts_by_source"])
    assert not result["passed"] and result["source_count_mismatches"] == ["a5_beta0_on"]
    assert not result["pre_intervention"]["a2"][0]["matched"]


def test_half_gain_and_independent_error_limits():
    gates = screen_run3a.read(screen_run3a.PLAN)["gates"]
    metrics = {arm: dict(recall=.9, precision=.9, oa=.99, iou=.81, kappa=.89, f1=.9, mixed_f1=.6,
                         tp=20, fp=12, fn=12, tn=30, mixed_tp=5, mixed_fp=2, mixed_fn=2,
                         pure_bg_fp=10, pure_change_fn=10) for arm in ARMS}
    for arm in ("a2_on", "a5_on"):
        metrics[arm].update(mixed_f1=.8, pure_bg_fp=30, pure_change_fn=40)
    for arm in CANDIDATES:
        metrics[arm].update(f1=.91, mixed_f1=.7, pure_bg_fp=20, pure_change_fn=25)
    timing = {arm: dict(device="cuda", hardware="5090", visible_devices="0", torch="torch", threads=4,
                        mode="single", schedule="interleaved", input="synthetic_resident_rgb_pair",
                        precision="fp32", size=256, batch_size=1, warmup=50, runs=300,
                        p50_ms=10 if arm == "a0" else 8.5) for arm in ARMS}

    def action(paired=True):
        return decide(metrics, timing, gates, paired)["candidates"]["a5_center_low"]["action"]

    assert action(False) == "investigate_pairing"
    assert action() == "confirm_candidate"
    timing["a5_center_low"]["p50_ms"] = 8.51
    assert action() == "optimize_latency"
    timing.clear()
    assert action() == "measure_latency"
    candidate = metrics["a5_center_low"]
    candidate["f1"] = .9
    assert action() == "revise_accuracy"
    for key, value in [("mixed_f1", .6999), ("pure_bg_fp", 21), ("pure_change_fn", 26)]:
        prior = candidate[key]
        candidate[key] = value
        assert action() == "revise_tradeoff"
        candidate[key] = prior
