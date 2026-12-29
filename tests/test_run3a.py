import json

import pytest
import torch

from models import train
from models.experiment import run_path
from models.innovations.run3a import center_correction
from test_training import tiny_run
from tools import screen_run2a, screen_run2b, screen_run3a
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
