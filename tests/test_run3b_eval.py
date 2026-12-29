import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from tools.run2a_source_pairs import COUNTS
from tools.run3b_eval import evaluate


def _first(counts):
    return (torch.arange(4)[None] < torch.tensor(counts)[:, None])[:, :, None, None]


def test_directional_changes_source_alignment_and_retention():
    y = F.pixel_shuffle(_first([0, 1, 2, 3, 4]).float(), 2)[:, 0]
    data = TensorDataset(torch.arange(5), torch.zeros(5), y)
    data.names = ["val_9_0.png", "val_1_0.png", "val_9_1.png", "val_1_1.png", "val_1_2.png"]
    masks = {"b0": _first([0, 0, 3, 4, 4]), "b3": _first([1, 1, 2, 3, 2]),
             "a2_on": _first([0, 1, 2, 2, 4]), "a1": _first([0, 0, 2, 3, 4])}

    def predict(index, _):
        return {arm: cells[index] for arm, cells in masks.items()}

    loader = DataLoader(data, batch_size=2)
    m, rows = evaluate(loader, predict, "cpu")
    assert rows["b3"] == [[6, 0, 2, 4, 0, 0, 0, 2], [2, 1, 0, 2, 0, 0, 1, 0]]
    for key, result in m.items():
        assert [sum(col) for col in zip(*rows[key])] == [result[k] for k in COUNTS]
        assert sum(result["pure_bg_fp_bands"]) == result["pure_bg_fp"]
        assert sum(result["pure_change_fn_bands"]) == result["pure_change_fn"]
        assert result["changes_vs_b0"]["errors"] == result["fp"] + result["fn"]
    assert m["b3"]["count_confusion"] == [[int(j == k) for j in range(5)] for k in (1, 1, 2, 3, 2)]
    assert m["b3"]["mixed_count_mae"] == 0 and m["b3"]["mixed_count_accuracy"] == 1
    assert m["b0"]["mixed_count_mae"] == 1 and m["b0"]["mixed_count_accuracy"] == 0
    assert m["b3"]["changes_vs_b0"] == {
        "errors": 3, "corrected": 3, "broken": 3, "net_corrected": 0,
        "added_pixels": 2, "removed_pixels": 4, "corrected_add": 1, "broken_add": 1,
        "corrected_remove": 2, "broken_remove": 2, "more_cells": 2, "fewer_cells": 3, "changed_cells": 5,
    }
    assert [row["net_corrected"] for row in m["b3"]["by_k_vs_b0"]] == [-1, 1, 1, 1, -2]
    assert m["b3"]["pure_change_fn_bands"] == [0, 0, 2]
    assert m["b3"]["mixed_hits_vs_on"]["hits"] == 5
    assert m["b3"]["mixed_hits_vs_on"]["missed_by_a1"] == 1
    assert m["b0"]["mixed_hits_vs_on"]["fraction_missed_by_a1_kept"] == 0
    assert m["b3"]["mixed_hits_vs_on"]["fraction_missed_by_a1_kept"] == 1

    dev, rows = evaluate(loader, predict, "cpu", detailed=False)
    assert not rows
    for arm in dev:
        assert dev[arm] == {k: m[arm][k] for k in dev[arm]}


def test_cell_distance_bands_and_no_mixed_hit_denominator():
    y = torch.zeros(1, 20, 20)
    y[0, :2, :2] = 1
    pred = y.clone()
    pred[0, 1, [3, 4, 10]] = 1
    data = TensorDataset(pred, pred, y)
    data.names = ["val_1_1.png"]

    def predict(mask, _):
        cells = F.pixel_unshuffle(mask[:, None], 2).bool()
        return {"b0": cells, "a1": cells, "a2_on": cells}

    m, _ = evaluate(DataLoader(data), predict, "cpu")
    assert m["b0"]["pure_bg_fp_bands"] == [1, 1, 1]
    assert m["b0"]["mixed_count_mae"] is None
    assert m["b0"]["mixed_count_accuracy"] is None
    assert m["b0"]["mixed_hits_vs_on"]["fraction_missed_by_a1_kept"] is None
