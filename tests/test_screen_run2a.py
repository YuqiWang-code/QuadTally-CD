import json

import pytest
import torch

import models.train as trainer
from models.experiment import check_plan_device, run_path
from test_training import tiny_run
from tools import screen_run2a as screening
from tools.run2a_decision import ARMS


def test_unpinned_cuda_cannot_start_training_or_screen(monkeypatch):
    plan = json.loads(screening.PLAN.read_text())
    monkeypatch.setattr("models.experiment.subprocess.check_output", lambda *a, **kw: "GPU-physical-one\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-other")
    with pytest.raises(ValueError, match="physical GPU 1"):
        check_plan_device(plan, torch.device("cuda"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-physical-one")
    check_plan_device(plan, torch.device("cuda"))
    with pytest.raises(ValueError, match="physical GPU 1"):
        check_plan_device(plan, torch.device("cuda:1"))


def test_end_to_end_screen_and_recover_dev_choices(tmp_path, monkeypatch):
    args = tiny_run(tmp_path)
    plan = json.loads(screening.PLAN.read_text())
    plan.update(steps=2, batch_size=2, eval_every=2, warmup=1, save_every=1, mixed_after=1,
                benchmark={"size": 32, "warmup": 1, "runs": 2})
    args.plan.write_text(json.dumps(plan))
    monkeypatch.setattr(trainer, "code_commit", lambda: "test-revision")
    monkeypatch.setattr(screening, "code_commit", lambda: "test-revision")
    args.seed = 36
    for arm in plan["variants"]:
        args.variant = arm
        trainer.train(args)
    parameters = (plan, args.output_root, args.checkpoint_root, args.data_root, torch.device("cpu"))
    report = screening.screen(*parameters)
    assert report["status"] == "completed" and report["split"] == "val"
    assert set(report["metrics"]) == set(report["timing"]) == set(ARMS)
    assert "gate_weights" not in report["selection"]
    assert report["timing"]["a5_beta0"]["parameters"] == 593076
    assert report["selection"]["fit_images"] == report["selection"]["dev_images"] == 1
    assert report["decision"]["candidates"]["a5_beta0"]["speed"]["meets_target"] is None
    for row in report["metrics"].values():
        assert sum(item["errors"] for item in row["by_k_vs_beta0"]) == row["fp"] + row["fn"]
        assert sum(row["pure_bg_fp_bands"]) == row["pure_bg_fp"]
        assert sum(row["pure_change_fn_bands"]) == row["pure_change_fn"]
    checkpoint = args.checkpoint_root / run_path(plan, "a5", plan["dataset"], 36) / "readouts.pth"
    assert len(torch.load(checkpoint, weights_only=True)["metadata"]["gate_weights"]) == 17
    monkeypatch.setattr(screening, "fit_readouts", lambda *a: pytest.fail("must reuse dev choices"))
    again = screening.screen(*parameters)
    assert report["metrics"] == again["metrics"]
    assert report["selection"] == again["selection"]
