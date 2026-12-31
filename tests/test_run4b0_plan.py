"""Check the two locked confirmation seeds, paired weights and late snapshots."""

import pytest
import torch

import models.train as trainer
from models.build import load_model
from models.experiment import run_path, save_json
from models.model import build_model
from test_training import tiny_run
from tools import run4b0_plan as b0


def test_confirmation_protocol():
    plan = b0.read(b0.PLAN)
    b0.validate_plan(plan)
    assert b0.tail_steps(plan) == [35750, 38500, 41250, 44000, 46750, 49500]
    assert b0.tail_path(b0.PLAN.parent, 49500, plan).name == "last.pth"
    for key, value in (("variants", [*b0.ARMS, "a2_c2"]), ("seeds", [36, 42]),
                       ("reference", {**plan["reference"], "seed": 42}), ("steps", 45000),
                       ("paired_init", False), ("gpu", 1), ("workers", 0), ("tail_snapshots", 5),
                       ("primary", {**plan["primary"], "metric": "best_val.f1"})):
        with pytest.raises(ValueError, match=key):
            b0.validate_plan({**plan, key: value})


def test_paired_init_across_arms_and_distinct_seeds(tmp_path):
    args = tiny_run(tmp_path)
    initial = []
    for seed in (42, 73):
        shared = {}
        for arm in b0.ARMS:
            torch.manual_seed(seed)
            net = build_model(arm, args.pretrained, paired_init=True)
            if arm == "a0":
                a0 = net.state_dict()
                initial.append(a0["head1.0.diff.0.weight"])
                continue
            for name, value in net.state_dict().items():
                if name.startswith("backbone."):
                    expected = a0[name.removeprefix("backbone.")]
                else:
                    expected = shared.setdefault(name, value)
                assert torch.equal(value, expected), (seed, arm, name)
    assert not torch.equal(*initial)


def test_tail_snapshots_survive_interruption_before_last_commit(tmp_path, monkeypatch):
    args = tiny_run(tmp_path)
    plan = b0.read(b0.PLAN)
    plan.update(steps=3, warmup=1, batch_size=2, mixed_after=1, eval_every=1, save_every=1,
                tail_snapshots=2, workers=0, training_pairs=10, validation_pairs=2,
                pretrained=args.pretrained.name)
    save_json(args.plan, plan)
    monkeypatch.setattr(b0, "validate_plan", lambda p: None)
    monkeypatch.setattr(b0, "check_tiles", lambda names, count: None)
    monkeypatch.setattr(trainer, "code_commit", lambda: "b0-test")
    args.variant, args.seed, args.resume = "a2_c3d", 73, "auto"
    rel = run_path(plan, args.variant, plan["dataset"], args.seed)
    expected = trainer.train(args)
    reference = args.checkpoint_root / rel
    args.output_root, args.checkpoint_root = tmp_path / "retry", tmp_path / "retry_weights"
    folder = args.checkpoint_root / rel
    save = trainer.save_weights

    def interrupt(path, checkpoint):
        if path.name == "last.pth" and checkpoint["step"] == 2:
            raise InterruptedError
        save(path, checkpoint)

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "save_weights", interrupt)
        with pytest.raises(InterruptedError):
            trainer.train(args)
    assert (folder / "val_2.pth").exists() and not (folder / "val_1.pth").exists()
    assert load_model(folder / "last.pth")[1]["step"] == 1
    assert trainer.train(args) == expected
    for step in b0.tail_steps(plan):
        lhs, checkpoint = load_model(b0.tail_path(folder, step, plan))
        rhs, _ = load_model(b0.tail_path(reference, step, plan))
        assert checkpoint["step"] == step and checkpoint["seed"] == 73
        assert checkpoint["recompute_high_res"] and checkpoint["pretrained_scope"]["encoder_keys"] == 226
        torch.testing.assert_close(lhs.state_dict(), rhs.state_dict(), rtol=0, atol=0)
    assert b0.completed_stage(plan, args.output_root, "b0-test", [args.variant], 73) == {args.variant: expected}
    cfg_path = args.output_root / rel / "config.json"
    cfg = b0.read(cfg_path)
    cfg["pretrained_scope"]["encoder_params"] = 0
    save_json(cfg_path, cfg)
    with pytest.raises(ValueError, match="IAILD"):
        b0.completed_stage(plan, args.output_root, "b0-test", [args.variant], 73)
