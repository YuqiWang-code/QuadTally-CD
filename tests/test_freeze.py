import json
import sys

import pytest
import torch
from PIL import Image

from models import test as evaluation
from models.data.normalization import NORMALIZATION
from models.data.split import levir_partition
from models.model import build_model
from tools.freeze import freeze


@pytest.fixture
def candidate(tmp_path):
    root = tmp_path / "LEVIR-CD-256"
    for folder in ("list", "A", "B", "label"):
        (root / folder).mkdir(parents=True)
    train = [f"train_{i}_0.png" for i in range(10)]
    (root / "list/train.txt").write_text("\n".join(train), encoding="utf-8")
    for split in ("val", "test"):
        (root / f"list/{split}.txt").write_text(split + ".png\n", encoding="utf-8")
    for name in levir_partition(train)["dev"] + ["val.png", "test.png"]:
        for phase in ("A", "B"):
            Image.new("RGB", (32, 32)).save(root / phase / name)
        Image.new("L", (32, 32), 255).save(root / "label" / name)

    model = build_model("a5_17")
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    src = tmp_path / "a5_17.pth"
    state = dict(variant="a5_17", seed=36, dataset=root.name, partition="source80", step=46750,
                 steps=49500, normalization=NORMALIZATION[root.name], version="v1_quadtally",
                 run="Run1", code_commit="training", calibration={"strength": .3}, model=model.state_dict())
    torch.save(state, src)
    return src, tmp_path / "candidate.json", tmp_path


def test_dev_threshold_freeze_reuses_snapshot_and_prevents_repeated_test(candidate, monkeypatch):
    src, manifest, root = candidate
    record = freeze(src, manifest, root, dev_recall=.92, dual_view=True)
    assert record["calibration"]["strength"] == .3 and record["dual_view"]
    assert len(record["selection"]["names"]) == 1
    # All positive scores tie at 0.5. The selected strict cutoff retains the entire tie.
    assert .49 < record["threshold"] < .5 and record["selection"]["achieved_recall"] == 1.
    assert record["splits"]["test"] == ["test.png"]
    with pytest.raises(ValueError, match="unfrozen"):
        freeze(src, root / "other.json", root, dual_view=True)
    src.write_bytes(b"original no longer available")
    val = evaluation.evaluate_frozen(manifest, "val", "cpu")
    assert val["recall"] == 1.
    result = evaluation.evaluate_frozen(manifest, "test", "cpu")
    assert result["threshold"] == record["threshold"]
    assert result["recall"] == 1. and result["dual_view"]
    assert json.loads((root / "candidate.test.json").read_text()) == result
    monkeypatch.setattr(evaluation, "load_model", lambda *args: pytest.fail("already evaluated"))
    with pytest.raises(FileExistsError):
        evaluation.evaluate_frozen(manifest, "test", "cpu")


def test_changed_manifest_and_split_are_rejected_before_testing(candidate):
    src, manifest, root = candidate
    record = freeze(src, manifest, root, threshold=.61)
    assert record["threshold"] == .61 and record["selection"]["source"] == "fixed"
    manifest.write_text(json.dumps({**record, "threshold": .1}), encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest differs"):
        evaluation.evaluate_frozen(manifest, "test", "cpu")
    manifest.write_text(json.dumps(record), encoding="utf-8")
    (root / "LEVIR-CD-256/list/test.txt").write_text("other.png")
    with pytest.raises(ValueError, match="test list"):
        evaluation.evaluate_frozen(manifest, "test", "cpu")
    assert not (root / "candidate.test.json").exists()


def test_unversioned_checkpoint_and_full_partition(candidate):
    src, manifest, root = candidate
    state = torch.load(src, map_location="cpu", weights_only=True)
    state.pop("code_commit")
    state["partition"] = "full"
    torch.save(state, src)
    with pytest.raises(ValueError, match="training-commit"):
        freeze(src, manifest, root)
    with pytest.raises(ValueError, match="source80"):
        freeze(src, manifest, root, training_commit="f3233ea", dev_recall=.92)
    assert freeze(src, manifest, root, training_commit="f3233ea")["training_commit"] == "f3233ea"


@pytest.mark.parametrize("flags", [
    ["--checkpoint", "best.pth"], ["--freeze", "candidate.json", "--threshold", ".5"],
    ["--freeze", "candidate.json", "--dual-view"], ["--freeze", "candidate.json", "--output", "other.json"],
])
def test_final_test_accepts_only_frozen_settings(flags, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["models.test", "--device", "cpu", "--split", "test", *flags])
    with pytest.raises(SystemExit) as exc:
        evaluation.main()
    assert exc.value.code == 2
