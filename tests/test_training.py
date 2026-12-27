import json
import sys
from argparse import Namespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

import models.train as trainer
from models.backbones.schanger import _upsample
from models.build import load_model
from models.data import ChangeDataset
from models.data.split import levir_partition
from models.engine import evaluate
from models.losses import change_loss
from models.model import build_model
from models.train import DEFAULT_PLAN, train


def test_train_and_calibration_use_disjoint_source_images():
    names = [f"train_{i}_{j}.png" for i in range(1, 446) for j in range(16)]
    parts = levir_partition(names)
    assert [len(p) for p in parts.values()] == [5696, 704, 720]
    assert levir_partition(names[::-1]) == parts
    sources = {key: {n.rsplit("_", 1)[0] for n in group} for key, group in parts.items()}
    assert sum(map(len, sources.values())) == len(set.union(*sources.values())) == 445


def tiny_run(tmp_path):
    torch.set_num_threads(1)
    dataset = "LEVIR-CD-256"
    root = tmp_path / dataset
    for directory in ("A", "B", "label", "list"):
        (root / directory).mkdir(parents=True)
    for split, count in [("train", 10), ("val", 2)]:
        names = [f"{split}_{i}_0.png" for i in range(count)]
        (root / "list" / f"{split}.txt").write_text("\n".join(names))
        for i, name in enumerate(names):
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[3 + i:19, 7:23] = 255
            Image.fromarray(mask).save(root / "label" / name)
            for phase, pixels in (("A", mask), ("B", 255 - mask)):
                Image.fromarray(pixels).convert("RGB").save(root / phase / name)

    init = tmp_path / "pretrained.pth"
    state = build_model("a0").state_dict()
    torch.save({"state_dict": {k: v for k, v in state.items() if ".diff." not in k}}, init)
    plan = json.loads(DEFAULT_PLAN.read_text())
    plan.update(steps=3, warmup=1, eval_every=2, mixed_after=1, batch_size=2)
    planfile = tmp_path / "plan.json"
    planfile.write_text(json.dumps(plan))
    args = Namespace(plan=planfile, variant="a5", dataset=None, data_root=tmp_path, workers=0,
                     pretrained=init, output_root=tmp_path / "out", checkpoint_root=tmp_path / "ckpt",
                     device="cpu")
    return args


def test_train_validate_and_restore(tmp_path):
    args = tiny_run(tmp_path)
    dataset = "LEVIR-CD-256"
    summary = train(args)
    assert summary["step"] == 3
    assert summary["best_step"] in (2, 3)
    for tag in ("best", "last"):
        model, ckpt = load_model(next(args.checkpoint_root.rglob(tag + ".pth")))
        data = ChangeDataset(tmp_path, dataset, "val", normalization=ckpt["normalization"])
        assert ckpt["training_pairs"] == 8
        assert evaluate(model, DataLoader(data, batch_size=2), "cpu") == summary[tag + "_val"]


def test_paired_initialization(tmp_path):
    args = tiny_run(tmp_path)
    models = {}
    for variant in ("a0", "a1", "a2", "a5"):
        torch.manual_seed(36)
        models[variant] = build_model(variant, args.pretrained, paired_init=True)
    reference = models["a0"].state_dict()
    for variant in ("a1", "a2", "a5"):
        trunk = models[variant] if variant == "a1" else models[variant].backbone
        for key, value in trunk.state_dict().items():
            expected = reference[key]
            if variant == "a1" and key == "head6.0.conv.weight":
                expected = expected[:, :4]
            assert torch.equal(value, expected), key
    for key, value in models["a2"].state_dict().items():
        assert torch.equal(value, models["a5"].state_dict()[key]), key
    torch.manual_seed(42)
    another = build_model("a1", args.pretrained, paired_init=True)
    assert not torch.equal(another.head1[0].diff[0].weight, models["a1"].head1[0].diff[0].weight)


def test_deterministic_upsample_and_count_loss_match_gradients():
    original = torch.are_deterministic_algorithms_enabled()
    x = torch.randn(2, 4, 7, 9, requires_grad=True)
    grad = torch.randn(2, 4, 24, 32)
    target = torch.randint(0, 2, (2, 24, 32)).float()
    logits = torch.randn(2, 5, 12, 16, requires_grad=True)

    def run(mode):
        torch.use_deterministic_algorithms(mode)
        y = _upsample(x, grad.shape[-2:])
        scores = {"logits": y[:, :1], "maps": (), "logq": logits.log_softmax(dim=1)}
        loss = change_loss(scores, target)
        dx, dq = torch.autograd.grad((y * grad).sum() + loss, (x, logits))
        return y, loss, dx, dq

    try:
        torch.testing.assert_close(run(True), run(False), rtol=1e-5, atol=1e-5)
    finally:
        torch.use_deterministic_algorithms(original)


def test_registered_training_plan(tmp_path):
    args = tiny_run(tmp_path)
    plan = json.loads(args.plan.read_text())
    plan.update(run="Run2", seeds=[36, 42], approved=False)
    args.plan.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="not approved"):
        train(args)
    plan["approved"] = True
    args.plan.write_text(json.dumps(plan))
    args.seed = 73
    with pytest.raises(ValueError, match="Seed"):
        train(args)
    args.seed, args.dataset = 42, "SYSU"
    with pytest.raises(ValueError, match="Dataset"):
        train(args)
    assert not args.output_root.exists()


@pytest.mark.parametrize("workers", [0, 1 if sys.platform == "win32" else 2])
def test_resume_inside_epoch_keeps_augmentation_and_best(tmp_path, monkeypatch, workers):
    args = tiny_run(tmp_path)
    args.workers = workers

    # The fixture has a single validation batch. Only training needs prefetch.
    def loader(data, **options):
        if not data.train:
            options["num_workers"] = 0
        return DataLoader(data, **options)

    monkeypatch.setattr(trainer, "DataLoader", loader)
    plan = json.loads(args.plan.read_text())
    plan.update(run="Run2", steps=5, eval_every=2, save_every=3, paired_init=True, deterministic=True,
                approved=True, seeds=[36, 42])
    args.seed = 42
    args.plan.write_text(json.dumps(plan))
    monkeypatch.setattr(trainer, "code_commit", lambda: "training-test")
    full = train(args)
    csv = next(args.output_root.rglob("train_log.csv")).read_bytes()
    paths = [next(args.checkpoint_root.rglob(tag + ".pth")) for tag in ("best", "last")]
    args.output_root = tmp_path / "interrupted"
    args.checkpoint_root = tmp_path / "weights"
    args.resume = "auto"
    original = trainer.train_batch
    calls = 0

    def interrupt(*a, **kw):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise InterruptedError
        return original(*a, **kw)

    monkeypatch.setattr(trainer, "train_batch", interrupt)
    with pytest.raises(InterruptedError):
        train(args)
    last = torch.load(next(args.checkpoint_root.rglob("last.pth")), weights_only=True)
    assert last["step"] == 3 and last["resume"]["loss_count"] == 1
    assert last["seed"] == 42 and last["code_commit"] == "training-test"
    # Validation exports may be incomplete when the queue is stopped.
    next(args.output_root.rglob("train_log.csv")).write_bytes(b"partial")
    next(args.checkpoint_root.rglob("best.pth")).write_bytes(b"stale")
    monkeypatch.setattr(trainer, "train_batch", original)
    assert train(args) == full
    assert next(args.output_root.rglob("train_log.csv")).read_bytes() == csv
    for path in paths:
        lhs = torch.load(path, weights_only=True)
        rhs = torch.load(next(args.checkpoint_root.rglob(path.name)), weights_only=True)
        torch.testing.assert_close(lhs.pop("model"), rhs.pop("model"), rtol=0, atol=0)
        if path.name == "last.pth":
            left, right = lhs.pop("resume"), rhs.pop("resume")
            assert left["rng"].pop("numpy") == right["rng"].pop("numpy")
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        assert lhs == rhs

    plan["lr"] *= 2
    args.plan.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="lr"):
        train(args)
