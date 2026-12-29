import pytest
import torch
from torch.nn import functional as F

from models.metrics import ChangeMetrics
from tools.run4a_stats import SourceMetrics


def test_unordered_source_pairs_and_pooled_intervals():
    def cells(counts):
        return (torch.arange(4) < torch.tensor(counts)[:, None]).float()[:, :, None, None]

    target = F.pixel_shuffle(cells([0, 1, 4, 2]), 2)[:, 0]
    scores = {"p": cells([2, 0, 1, 2]), "c": cells([0, 1, 4, 4])}
    stats = SourceMetrics()
    stats.update("p", scores["p"][:2], target[:2], ["z", "a"])
    stats.update("p", scores["p"][2:], target[2:], ["z", "a"])
    stats.update("c", scores["c"].flip(0), target.flip(0), ["a", "z", "a", "z"])
    metrics, contrasts = stats.compute([("c", "p")])
    for name, logits in scores.items():
        meter = ChangeMetrics()
        meter.update(F.pixel_shuffle(logits, 2)[:, 0] > 0, target)
        assert metrics[name] == meter.compute()

    # Source z fixes five errors, source a adds one. Each draw uses two whole sources.
    diff = contrasts["c_minus_p"]
    assert diff["net_corrected"] == {"delta": 4, "percentile_95": [-2, 10]}
    assert diff["pure_bg_fp"] == {"delta": -2, "percentile_95": [-4, 0]}
    assert diff["pure_change_fn"] == {"delta": -3, "percentile_95": [-6, 0]}
    assert diff["mixed_f1_pp"] == {"delta": -5, "percentile_95": [-5, 0]}
    assert diff["f1_pp"]["delta"] == pytest.approx(100 * (14 / 16 - 6 / 12))
    assert diff["f1_pp"]["percentile_95"] == pytest.approx([-5, 100 * 5 / 7])


def test_unpaired_tile_counts_do_not_produce_intervals():
    stats = SourceMetrics()
    logits, target = torch.zeros(3, 4, 2, 3), torch.zeros(3, 4, 6)
    stats.update("p", logits, target, ["a", "b", "a"])
    stats.update("d", logits, target, ["a", "b", "b"])
    with pytest.raises(ValueError, match="Unpaired"):
        stats.compute([("d", "p")])
