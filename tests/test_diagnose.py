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


def test_h_is_newly_recovered_mixed_pixels_at_per_model_recall():
    y = torch.zeros(9, 2, 2, dtype=torch.bool)
    y[:5] = True
    y[5:8, 0, 0] = True
    y[8, 0] = True
    single = torch.zeros_like(y, dtype=torch.float32)
    single[y] = torch.arange(1, 26) / 25
    ref, dual = single.clone(), single.clone()
    ref[0, 0], ref[5:7, 0, 0] = torch.tensor([.84, .88]), torch.tensor([.04, .08])
    dual[0, 0, 0], dual[5, 0, 0] = .84, .04
    point = compare_views(single, dual, y, control=single, reference_a2=ref + .4)["92"]
    assert point["h_exact"] and point["a2_reference"]["threshold"] == pytest.approx(.48)
    assert point["mixed_tp_retention"] == pytest.approx(4 / 5)
    assert (point["h_total"], point["h_retained"], point["h_retention"]) == (2, 1, .5)
    assert point["range_squared"]["h_retention"] == 1.
    empty = compare_views(single, dual, y, reference_a2=single)["92"]
    assert empty["h_exact"] and empty["h_total"] == 0 and empty["h_retention"] is None
    tied = compare_views(single, dual, y, reference_a2=torch.zeros_like(single))["92"]
    assert not tied["h_exact"] and tied["h_retention"] is None
    assert tied["a2_reference"]["inclusive"]["tp"] == 25


@pytest.mark.parametrize("field,other", [("seed", 42), ("dataset", "SYSU-CD-256"), ("partition", "full")])
def test_reference_must_match_source_run(tmp_path, monkeypatch, field, other):
    state = dict(variant="a5_17", seed=36, dataset="LEVIR-CD-256", partition="source80",
                 normalization={}, version="v1_quadtally", run="Run1", steps=49500)
    states = iter([state, {**state, "variant": "a2", field: other}])
    monkeypatch.setattr("tools.diagnose_v1.load_model", lambda *args: (None, next(states)))
    with pytest.raises(ValueError, match=field):
        diagnose(tmp_path / "cal.pth", tmp_path, tmp_path / "out.json", "cpu", reference_a2=tmp_path / "a2.pth")


@pytest.mark.parametrize("paired", [False, True])
def test_diagnose_val_only_two_forwards_per_batch(tmp_path, monkeypatch, paired):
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
    ckpt = {"dataset": root.name, "variant": "a5_17", "normalization": NORMALIZATION[root.name],
            "version": "v1_quadtally", "run": "Run2", "partition": "source80", "seed": 42,
            "steps": 49500, "step": 46750, "code_commit": "training"}
    ref_calls = []
    models = [(model, ckpt)]
    if paired:
        a2 = build_model("a2").eval()
        a2.register_forward_hook(lambda _, inputs, output: ref_calls.append(len(inputs[0])))
        models.append((a2, {**ckpt, "variant": "a2", "step": 24750}))
    monkeypatch.setattr("tools.diagnose_v1.load_model", lambda *args: models.pop(0))
    output = tmp_path / "diagnostics.json"
    report = diagnose(tmp_path / "a5_17.pth", tmp_path, output, "cpu", batch_size=2,
                      reference_a2=tmp_path / "a2.pth" if paired else None)
    assert calls == [2, 2, 1, 1]
    assert (report["run"], report["seed"], report["training_commit"]) == ("Run2", 42, "training")
    if paired:
        assert ref_calls == [2, 1] and report["a2_step"] == 24750
        assert "h_exact" in report["recall_pct"]["92"]
    assert report["tiles"] == 3 and report["split"] == "val"
    assert "range_squared" in report["recall_pct"]["92"]
    assert report["recall_pct"]["92"]["target_tp"] == 3 * 32**2 * 92 // 100
    assert json.loads(output.read_text(encoding="utf-8")) == report
