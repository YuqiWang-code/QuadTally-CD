import numpy as np
import pytest
import torch
from PIL import Image

from models.data import ChangeDataset, canonical_dataset
from models.metrics import ChangeMetrics
from tools.dataset_stats import scan_split


@pytest.fixture
def pairs(tmp_path):
    directory = tmp_path / "CDD-CD-256"
    for folder in ("A", "B", "label", "list"):
        (directory / folder).mkdir(parents=True)
    for name, mask in (("z.png", [[1, 127], [128, 255]]), ("a.png", [[0, 0], [0, 0]])):
        label = np.array(mask, dtype=np.uint8)
        Image.fromarray(label).save(directory / "label" / name)
        for phase, x in (("A", label), ("B", 255 - label)):
            Image.fromarray(x).convert("RGB").save(directory / phase / name)
    for split, names in (("train", "z.png"), ("val", "z.png\na.png"), ("test", "a.png")):
        (directory / "list" / f"{split}.txt").write_text(names + "\n", encoding="utf-8")
    return directory


def test_list_order_mask_and_time_specific_stats(pairs):
    dataset = ChangeDataset(pairs.parent, "cdd", "val")
    a, b, target = dataset[0]
    assert a.shape == b.shape == (3, 2, 2)
    assert target.tolist() == [[0, 0], [1, 1]]
    assert a[0, 1, 1].item() == pytest.approx((1 - 0.3538937002) / 0.1533362966)
    assert b[0, 1, 1].item() == pytest.approx(-0.4732441991 / 0.1606831527)
    assert not dataset[1][2].any()
    assert scan_split(pairs, "val") == {
        "count": 2, "pixels": 8, "changed": 2, "all_background": 1, "change_ratio_pct": 25.0,
    }


def test_train_swaps_after_normalization_and_preserves_geometry(pairs, monkeypatch):
    a, b, mask = ChangeDataset(pairs.parent, "CDD-CD", "val")[0]
    monkeypatch.setattr("models.data.dataset.random.random", lambda: 0.1)
    monkeypatch.setattr("models.data.dataset.random.randrange", lambda _: 1)
    sample = ChangeDataset(pairs.parent, "CDD-CD-256", "train")[0]
    for actual, original in zip(sample, (b, a, mask)):
        torch.testing.assert_close(actual, original.flip(-1).rot90(1, (-2, -1)))


def test_whu_uses_only_train_stats(pairs):
    directory = pairs.rename(pairs.parent / canonical_dataset("WHU"))
    dataset = ChangeDataset(directory.parent, "WHU-CD", "val")
    assert dataset.normalization["A"]["means"] == pytest.approx([511 / 1020] * 3)
    test = ChangeDataset(directory.parent, "WHU", "test", normalization=dataset.normalization)
    torch.testing.assert_close(test[0][0], dataset[1][0])


def test_global_metrics_and_disjoint_error_groups():
    metrics = ChangeMetrics()
    # One pure background and one pure change cell.
    metrics.update(torch.tensor([[[1, 1, 1, 0], [0, 0, 1, 1]]]),
                   torch.tensor([[[0, 0, 1, 1], [0, 0, 1, 1]]]))
    # Two mixed cells.
    metrics.update(torch.tensor([[[1, 1, 0, 0], [0, 1, 0, 0]]]),
                   torch.tensor([[[1, 0, 0, 1], [0, 1, 0, 0]]]))
    assert metrics.compute() == pytest.approx({
        "tp": 5, "fp": 3, "fn": 2, "tn": 6,
        "recall": 5 / 7, "precision": 5 / 8, "oa": 11 / 16, "f1": 2 / 3,
        "iou": 0.5, "kappa": 0.375,
        "mixed_tp": 2, "mixed_fp": 1, "mixed_fn": 1, "mixed_f1": 2 / 3,
        "pure_bg_fp": 2, "pure_change_fn": 1,
    })


def test_kappa_keeps_negative_agreement():
    metrics = ChangeMetrics()
    target = torch.tensor([[[0, 1], [0, 1]]])
    metrics.update(1 - target, target)
    assert metrics.compute()["kappa"] == -1


def test_no_change_patch():
    metrics = ChangeMetrics()
    target = torch.zeros(2, 2, 2)
    metrics.update(target, target)
    scores = metrics.compute()
    assert scores["oa"] == 1
    assert scores["mixed_f1"] == scores["f1"] == 0
