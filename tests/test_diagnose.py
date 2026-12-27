import json

import pytest
import torch
from PIL import Image

from models.data.normalization import NORMALIZATION
from models.model import build_model
from tools.diagnose_v1 import compare_views, diagnose


def test_global_threshold_and_mixed_retention():
    # Six pure changes, one mixed cell and one all-background tile.
    y = torch.zeros(8, 2, 2, dtype=torch.bool)
    y[:6] = True
    y[6, 0, 0] = True
    single = torch.zeros_like(y, dtype=torch.float32)
    single[y] = torch.arange(1, 26) / 25
    single[6, 1] = torch.tensor([.09, .08])
    single[7, 0, 0] = .1
    dual = single.clone()
    dual[0, 0, 0], dual[6, 0, 0] = 1., .04
    dual[6, 1, 0], dual[7, 0, 0] = .07, .03
    report = compare_views(single, dual, y)
    assert [report[p]["target_tp"] for p in ("90", "92", "94")] == [22, 23, 23]
    point = report["92"]
    assert point["exact"] and point["mixed_tp_retention"] == 0.
    a, b = point["single"], point["asymmetric"]
    assert a["threshold"] == pytest.approx(.08)
    assert a["tp"] == b["tp"] == 23
    assert (a["pure_bg_fp"], a["pure_change_fn"], a["mixed_fp"]) == (1, 2, 1)
    assert (b["pure_bg_fp"], b["pure_change_fn"], b["mixed_fp"]) == (0, 1, 0)
    assert a["mixed_count_mae"] == 1
    assert a["f1"] == pytest.approx(46 / 50)


def test_tied_scores_show_both_attainable_recalls():
    mask = torch.tensor([[[1, 0], [1, 0]]])
    scores = torch.full((1, 2, 2), 0.5)
    result = compare_views(scores, scores, mask)["92"]
    assert not result["exact"] and result["target_tp"] == 1
    row = result["single"]
    assert (row["tp"], row["fp"]) == (0, 0)
    assert (row["inclusive"]["tp"], row["inclusive"]["fp"]) == (2, 2)
    with pytest.raises(ValueError, match="without changed pixels"):
        compare_views(scores, scores, torch.zeros_like(mask))


def test_diagnose_val_only_two_forwards_per_batch(tmp_path, monkeypatch):
    root = tmp_path / "LEVIR-CD-256"
    for folder in ("A", "B", "label", "list"):
        (root / folder).mkdir(parents=True)
    names = ["a.png", "b.png", "c.png"]
    (root / "list/val.txt").write_text("\n".join(names), encoding="utf-8")
    for name in names:
        for phase in ("A", "B"):
            Image.new("RGB", (32, 32)).save(root / phase / name)
        Image.new("L", (32, 32), 255).save(root / "label" / name)
    calls = []
    model = build_model("a5_17").eval()
    model.register_forward_hook(lambda _, inputs, output: calls.append(len(inputs[0])))
    ckpt = {"dataset": root.name, "variant": "a5_17", "normalization": NORMALIZATION[root.name]}
    monkeypatch.setattr("tools.diagnose_v1.load_model", lambda *args: (model, ckpt))
    output = tmp_path / "diagnostics.json"
    report = diagnose(tmp_path / "a5_17.pth", tmp_path, output, "cpu", batch_size=2)
    assert calls == [2, 2, 1, 1]
    assert report["tiles"] == 3 and report["split"] == "val"
    assert "range_squared" in report["recall_pct"]["92"]
    assert report["recall_pct"]["92"]["target_tp"] == 3 * 32**2 * 92 // 100
    assert json.loads(output.read_text(encoding="utf-8")) == report
