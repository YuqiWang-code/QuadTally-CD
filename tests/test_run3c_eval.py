import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.innovations.run2a import FrozenReadout
from models.model import build_model
from tools.run2a_source_pairs import COUNTS
from tools.run3c_eval import evaluate_paths, timing_paths


@pytest.fixture
def paired():
    models = {key: build_model(key).eval() for key in ("a0", "a1")}
    for key in ("a2_off", "a2_on", "a5_beta0_on"):
        models[key] = FrozenReadout(build_model(key[:2]), 0)
    # Both medians are two. B0 selects none for low and all four for mid.
    for level, bias in (("low", -.1), ("mid", .1)):
        model = build_model("a2").eval().requires_grad_(False)
        model.backbone.head6[0].conv.weight.zero_()
        model.backbone.head6[0].conv.bias.fill_(bias)
        models[f"a2_{level}"] = model
    cells = torch.arange(4)[None] < torch.arange(5)[:, None]
    y = F.pixel_shuffle(cells.float()[:, :, None, None].expand(-1, -1, 16, 16), 2)[:, 0]
    data = TensorDataset(*torch.rand(2, 5, 3, 32, 32), y)
    data.names = ["val_9_0.png", "val_1_0.png", "val_9_1.png", "val_1_1.png", "val_2_0.png"]
    return models, DataLoader(data, batch_size=3), torch.device("cpu")


def test_each_b1_uses_its_own_b0_and_stable_ties(paired):
    scores, rows = evaluate_paths(*paired)
    assert tuple(rows) == ("a0", "a1", "a2_off", "a2_on", "a5_beta0_on",
                           "low_b0", "low_b1", "mid_b0", "mid_b1")
    for name, row in scores.items():
        assert [sum(col) for col in zip(*rows[name])] == [row[k] for k in COUNTS]
    assert rows["low_b1"] == rows["mid_b1"]
    for level, direction, net in (("low", "add", [-2, 0, 2, 2, 2]),
                                   ("mid", "remove", [2, 2, 2, 0, -2])):
        ref = f"{level}_b0"
        m = scores[f"{level}_b1"]
        by_k, edits = m[f"by_k_vs_{ref}"], m[f"changes_vs_{ref}"]
        assert [r[f"net_corrected_{direction}"] for r in by_k] == [n * 256 for n in net]
        assert [r["net_corrected"] for r in by_k] == [n * 256 for n in net]
        assert edits["net_corrected"] == edits[f"net_corrected_{direction}"] == 4 * 256
        assert edits["changed_cells"] == 5 * 256
        assert scores[ref][f"changes_vs_{ref}"]["changed_cells"] == 0
        assert m["mixed_count_accuracy"] == 1 / 3
        assert m["mixed_count_mae"] == 2 / 3

    timing = timing_paths(paired[0], paired[2], {"size": 32, "warmup": 1, "runs": 2})
    assert tuple(timing) == ("a0", "low_b0", "low_b1", "mid_b0", "mid_b1")
    assert all(row["passes"] == 1 and row["schedule"] == "interleaved" for row in timing.values())
    assert {timing[k]["parameters"] for k in timing if k != "a0"} == {593076}


def test_eval_and_timing_use_identical_count_decision(paired):
    def corrupt_count(model, inputs, output):
        output["logq"][:, 0] = 0

    paired[0]["a2_mid"].register_forward_hook(corrupt_count)
    with pytest.raises(ValueError, match="mid_b1"):
        evaluate_paths(*paired)
