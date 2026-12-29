import pytest
import torch

import models.train as trainer
from models.experiment import save_json
from test_training import tiny_run
from tools import run4a_plan as plan4, screen_run4a as screen4
from tools.run4a_decision import comparisons, decide
from tools.summarize import COUNTS, SCORES


def test_protocol_and_exact_selection():
    plan = plan4.read(plan4.PLAN)
    plan4.validate_plan(plan)
    for key, value in (("steps", 3000), ("warmup", 0), ("partition", "source80"),
                       ("selection", {"metric": "best_val.f1"})):
        with pytest.raises(ValueError, match=key):
            plan4.validate_plan({**plan, key: value})
    rows = {arm: {"last_val": dict(tp=3000000, fp=300000, fn=200000)} for arm in plan4.CONTEXTS}
    assert plan4.select_context(rows) == "a2_c1"
    rows["a2_c3"]["last_val"]["fp"] -= 1
    assert plan4.select_context(rows) == "a2_c3"


def test_performance_and_mechanism_are_separate():
    chosen, cd = "a2_c2", "a2_c2d"
    names = {arm for pair in comparisons(chosen) for arm in pair}
    metrics = {arm: {**dict.fromkeys(SCORES, .91), **dict.fromkeys(COUNTS, 10),
                     "whole_errors": 10, "pure_band_1_2_errors": 8} for arm in names}
    gates = plan4.read(plan4.PLAN)["gates"]
    params = dict.fromkeys(names, 600000)
    for arm, ref in (("a2_d", "d_off"), (cd, "cd_no_d")):
        metrics[arm]["vs_detail_off"] = dict(reference=ref, fixed_untouched_net_corrected=1,
                                              rank_at_z_net_tp=1, rank_at_u_net_tp=2)

    def action():
        return decide(metrics, params, chosen, gates, True)["action"]

    assert not decide(metrics, params, chosen, gates, False)["paired"]
    assert action() == "revise"
    metrics[cd].update(f1=.911, whole_errors=9, pure_bg_fp=8)
    assert action() == "confirm_performance_only"
    params[cd] = 5000000
    assert action() == "revise"
    params[cd] -= 1
    metrics[chosen].update(f1=.9106, pure_bg_fp=8, whole_errors=9)
    metrics["a2_d"]["f1"] = .9103
    assert action() == "confirm_combo"
    metrics["cd_uniform"]["f1"] = .911
    assert action() == "confirm_performance_only"
    metrics["cd_uniform"]["f1"] = .91
    metrics["a2_d"]["mixed_f1"] = .909
    assert action() == "confirm_performance_only"
    metrics["a2_d"]["mixed_f1"] = .91
    metrics["a2_d"]["vs_detail_off"]["fixed_untouched_net_corrected"] = 0
    assert action() == "confirm_performance_only"
    metrics[chosen]["f1"] = .912
    assert action() == "confirm_single"


def test_seven_short_runs_resume_locked_combo_and_replay(tmp_path, monkeypatch):
    args = tiny_run(tmp_path)
    plan = plan4.read(plan4.PLAN)
    plan.update(approved=True, steps=3, warmup=1, eval_every=2, mixed_after=1, save_every=1,
                training_pairs=10, validation_pairs=2, batch_size=2, pretrained=args.pretrained.name,
                benchmark=dict(size=32, warmup=1, runs=2), bootstrap=dict(draws=64, seed=36))
    save_json(args.plan, plan)
    args.seed, args.resume = 36, "auto"
    for mod in (trainer, screen4):
        monkeypatch.setattr(mod, "code_commit", lambda: "test")
    for mod in (plan4, screen4):
        monkeypatch.setattr(mod, "validate_plan", lambda p: None)
        monkeypatch.setattr(mod, "check_tiles", lambda names, count: [n.rsplit("_", 1)[0] for n in names])
    for args.variant in plan4.CONTROLS:
        trainer.train(args)
    combo = plan4.lock_selection(plan, args.output_root, "test")
    path = plan4.selection_path(plan, args.output_root)
    lock = plan4.read(path)
    args.variant = next(arm for arm in plan4.COMBOS if arm != combo)
    with pytest.raises(ValueError, match="locked"):
        trainer.train(args)
    save_json(path, {**lock, "combo": args.variant})
    with pytest.raises(ValueError, match="conflicts"):
        plan4.lock_selection(plan, args.output_root, "test")
    save_json(path, lock)
    args.variant = combo
    original = trainer.train_batch
    batches = 0

    def interrupt(*inputs):
        nonlocal batches
        batches += 1
        if batches == 3:
            raise InterruptedError
        return original(*inputs)

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "train_batch", interrupt)
        with pytest.raises(InterruptedError):
            trainer.train(args)
    assert plan4.lock_selection(plan, args.output_root, "test") == combo
    summary = trainer.train(args)
    for step in (1, 2):
        folder = args.output_root / plan4.run_path(plan, combo, plan["dataset"], args.seed)
        activity = plan4.read(folder / f"branch_activity_{step}.json")
        assert "context" in activity and "detail" in activity
        assert plan4.read(folder / "config.json")["pretrained_scope"]["encoder_keys"] == 226
    prior_keys = ("a0", "a1", "a2_on", "a2_off", "low_b0", "low_b1", "mid_b0", "mid_b1", "a5_beta0_on")
    counts = [4, 2, 2, 2, 1, 1, 1, 1]
    prior = dict(status="completed", split="val", pairing={"passed": True}, step=3,
                 code_commit=plan["reference"]["code_commit"], plan={**plan, **plan["reference"]},
                 metrics={k: {**dict.fromkeys(SCORES, .5), **dict(zip(screen4.COUNTS, counts))}
                          for k in prior_keys},
                 source_pairs=dict(columns=list(screen4.COUNTS), sources=["val_0", "val_1"],
                                   counts_by_source={k: [counts, [0] * len(counts)] for k in prior_keys}))
    save_json(args.output_root / "v1_quadtally/Run3-C_screen_report.json", prior)
    report = screen4.screen(plan, args.output_root, args.checkpoint_root, tmp_path, torch.device("cpu"))
    assert report["pairing"]["passed"] and len(report["metrics"]) == 19
    assert report["frozen_parameters"]["cd_off"] == summary["parameters"]
    assert report["costs"]["cd_off"]["active_parameters"] < summary["parameters"]
    assert report["training"][combo] == summary and set(report["timing"]) == set(report["metrics"])
    assert report["history"]["scope"] == "descriptive_only" and len(report["history"]["deltas"]) == 12
    assert "interaction" in report["source_pairs"]["contrasts"]
    primary = report["source_pairs"]["contrasts"][combo + "_minus_a2"]["f1_pp"]
    assert report["decision"]["primary_interval_pp"] == primary["percentile_95"]
    assert "counts_by_source" not in report["source_pairs"]
    with pytest.raises(ValueError, match="sources differ"):
        screen4.historical_comparison(prior, ["val_1", "val_0"], {}, {}, plan["bootstrap"], lock["chosen"])
