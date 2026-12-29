import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from tools.run2a_source_pairs import COUNTS
from tools.run4a_eval import evaluate_paths, timing_paths


class Scores(torch.nn.Module):
    """A deterministic one-cell prediction with distinct intervention outputs."""

    def __init__(self, full, **ablations):
        super().__init__()
        self.scores = {"full": full, **ablations}
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.forwards = 0

    def position_features(self, a, b, *, use_context=True, use_detail=True, use_affinity=True, uniform=False):
        if not use_affinity:
            key = "no_affinity"
        elif not use_context:
            key = "no_c" if use_detail else "off"
        else:
            key = "full" if use_detail else "no_d"
        return self.scores[key].expand(len(a), 1, 2, 2), None, (), None, None

    def forward(self, a, b):
        self.forwards += 1
        return {"logits": self.position_features(a, b)[0]}


@pytest.fixture
def paired():
    empty = torch.full((2, 2), -8.)
    correct = torch.tensor([[-8., 8.], [-8., -8.]])
    weak = torch.tensor([[.01, -8.], [-8., -8.]])
    models = {
        "a0": Scores(-empty), "a2": Scores(empty), "a2_c1": Scores(empty),
        "a2_c2": Scores(-weak), "a2_c3": Scores(correct),
        "a2_d": Scores(correct, no_d=weak, no_affinity=empty),
        "a2_c2d": Scores(weak, no_d=correct, no_c=-empty, off=empty, no_affinity=-weak),
    }
    truth = (correct > 0).float()
    y = torch.stack([truth, truth, torch.zeros_like(truth)])
    dataset = TensorDataset(*torch.zeros(2, 3, 3, 2, 2), y)
    dataset.names = ["val_z_0.png", "val_a_0.png", "val_z_1.png"]
    return models, DataLoader(dataset, batch_size=2), torch.device("cpu"), "a2_c2"


def test_source_pairing_and_matched_detail_interventions(paired):
    scores, rows = evaluate_paths(*paired)
    assert set(scores) == set(rows) == set(paired[0]) | {
        "a2_fixed", "c_fixed", "d_off", "cd_no_c", "cd_no_d", "cd_off",
        "d_no_affinity", "cd_no_affinity", "d_fixed", "cd_fixed", "d_uniform", "cd_uniform",
    }
    for name, m in scores.items():
        assert [sum(column) for column in zip(*rows[name])] == [m[k] for k in COUNTS]
        assert m["fp"] + m["fn"] == m["whole_errors"] + m["partial_errors"] + m["mixed_errors"]
        assert m["net_corrected"] == 2 - m["fp"] - m["fn"]
    assert rows["a2_d"] == [[1, 0, 0, 1, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 1, 0]]
    assert rows["a2_fixed"] == rows["cd_off"] == rows["d_no_affinity"] == rows["a2"]
    assert rows["c_fixed"] == rows["cd_no_c"] == rows["a0"]
    assert rows["cd_no_affinity"] == rows["a2_c2"] != rows["c_fixed"]

    # Smoothing alone suppresses d_off's weak corner. Only the incoming pixel is new.
    d = scores["a2_d"]["vs_detail_off"]
    assert d["reference"] == "d_off"
    assert d["rank_at_u_net_tp"] == d["rank_at_z_net_tp"] == 2
    assert d["corrected"] == 5 and d["broken"] == 1 and d["net_corrected"] == 4
    assert d["fixed_untouched_corrected"] == 2 and d["fixed_untouched_broken"] == 1
    assert d["fixed_untouched_net_corrected"] == scores["a2_d"]["net_corrected"] == 1

    # cd_no_d is confident and unaffected by smoothing. All edits count here.
    cd = scores["a2_c2d"]["vs_detail_off"]
    assert cd["reference"] == "cd_no_d"
    assert cd["rank_at_u_net_tp"] == cd["rank_at_z_net_tp"] == -2
    assert cd["fixed_untouched_corrected"] == 1 and cd["fixed_untouched_broken"] == 5
    assert cd["fixed_untouched_net_corrected"] == cd["net_corrected"] == -4


def test_timing_skips_count_readout_and_diagnostics(paired):
    models, _, device, chosen = paired
    timing = timing_paths(models, device, {"size": 2, "warmup": 1, "runs": 2}, chosen)
    assert len(timing) == 19 and set(models) <= set(timing)
    assert all(model.forwards == 0 for key, model in models.items() if key != "a0")
    for m in timing.values():
        assert m["passes"] == 1 and m["parameters"] == 1 and m["schedule"] == "interleaved"
        assert m["p95_ms"] >= m["p50_ms"] > 0 and m["peak_mib"] > 0


def test_rejects_mismatched_fast_masks_and_shuffled_sources(paired):
    models, loader, device, chosen = paired
    with pytest.raises(ValueError, match="dataset order"):
        evaluate_paths(models, DataLoader(loader.dataset, shuffle=True), device, chosen)
    models[chosen + "d"].register_forward_hook(lambda m, args, out: {"logits": -out["logits"]})
    with pytest.raises(ValueError, match="a2_c2d"):
        evaluate_paths(*paired)
