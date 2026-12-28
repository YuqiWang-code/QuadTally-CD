import json

import pytest
import torch

import models.train as train
from models.experiment import run_path
from test_training import tiny_run
from tools import screen_run2a, screen_run2b
from tools.run2b_decision import ARMS


def test_off_schedule_and_cross_phase_screen(tmp_path, monkeypatch):
    args = tiny_run(tmp_path)
    args.seed = 36
    device = torch.device("cpu")
    on = json.loads(screen_run2a.PLAN.read_text())
    off = json.loads(screen_run2b.PLAN.read_text())
    params = (args.output_root, args.checkpoint_root, args.data_root, device)
    for plan in (on, off):
        plan.update(steps=4, warmup=1, eval_every=1, batch_size=2, save_every=1,
                    benchmark={"size": 32, "warmup": 1, "runs": 2})
    on.update(mixed_after=2)
    off.update(mixed_after=4, bootstrap={"seed": 36, "draws": 50})
    off["reference"].update(code_commit="on-rev", mixed_after=2)
    weights = []
    batch = train.train_batch

    def trace(*arguments):
        weights.append(arguments[-1])
        return batch(*arguments)

    monkeypatch.setattr(train, "train_batch", trace)
    for phase, plan, revision in [(screen_run2a, on, "on-rev"), (screen_run2b, off, "off-rev")]:
        monkeypatch.setattr(train, "code_commit", lambda: revision)
        monkeypatch.setattr(phase, "code_commit", lambda: revision)
        args.plan.write_text(json.dumps(plan))
        for arm in plan["variants"]:
            args.variant = arm
            weights.clear()
            train.train(args)
            assert weights == ([0, 0, .1, .1] if phase is screen_run2a else [0] * 4)
        report = phase.screen(plan, *params)
        if phase is screen_run2a:
            archive = report
            assert screen_run2b.check_reference(off, *params[:2]) == archive

    saved = args.output_root / off["version"] / "Run2-B_screen_report.json"
    assert json.loads(saved.read_text())["status"] == "completed"
    assert report["pairing"]["passed"] and report["decision"]["paired"]
    assert report["training"]["a2_on"]["code_commit"] == "on-rev"
    assert report["training"]["a2_off"]["code_commit"] == "off-rev"
    assert set(report["timing"]) == set(report["metrics"]) == set(ARMS)
    assert report["source_pairs"]["n_sources"] == 2
    assert report["metrics"]["a5_beta0_on"] == archive["metrics"]["a5_beta0"]
    assert report["metrics"]["a2_on"] == archive["metrics"]["a2"]
    for name, items in report["pairing"]["pre_intervention"].items():
        assert name in ("a2", "a5")
        assert [item["step"] for item in items] == [1, 2]
    for k, interval in report["source_pairs"]["contrasts"].items():
        for metric, result in interval.items():
            assert result["delta"] == pytest.approx(report["decision"]["contrasts"][k][metric])

    with pytest.raises(ValueError, match="reference"):
        screen_run2b.check_reference({**off, "reference": {**off["reference"], "code_commit": "wrong"}},
                                    *params[:2])
    with pytest.raises(ValueError, match="paired setting"):
        screen_run2b.check_reference({**off, "lr": 1e-6}, *params[:2])
    with pytest.raises(ValueError, match="Wrong training version"):
        screen_run2b.load_phase(off, *params[:2], "on-rev", device)

    archive["metrics"]["a5_beta0"]["pure_bg_fp"] += 1
    csvfile = args.output_root / run_path(off, "a5", off["dataset"], 36) / "train_log.csv"
    lines = csvfile.read_text().splitlines()
    csvfile.write_text("\n".join([lines[0], *lines[2:]]) + "\n")
    failed = screen_run2b.check_pairing(on, off, args.output_root, archive, report["metrics"], report["training"])
    assert not failed["passed"]
    assert failed["replay_count_deltas"] == {"a5_beta0_on": {"pure_bg_fp": -1}}
    assert failed["pre_intervention"]["a5"][0]["off"] is None


def test_registered_ablation_has_only_the_planned_loss_change():
    plan = screen_run2b.read(screen_run2b.PLAN)
    assert plan["approved"] and plan["seeds"] == [36] and plan["gpu"] == 0
    assert plan["mixed_after"] == plan["steps"] == 49500
    assert plan["reference"]["gpu"] == 1 and plan["reference"]["mixed_after"] == 9900
    assert list(range(plan["eval_every"], plan["reference"]["mixed_after"] + 1, plan["eval_every"])) == [
        2750, 5500, 8250]
