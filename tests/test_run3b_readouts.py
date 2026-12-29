import json
import math

import pytest
import torch
from torch.nn import functional as F

from models.innovations.run3b import CountHead, DecisionModel, fit_head, lower_median, masks
from models.model import build_model


@torch.inference_mode()
def test_full_fit_recovers_natural_frequencies_and_freezes_the_head():
    n = torch.tensor([16, 8, 4, 2, 2])
    counts = torch.arange(5).repeat_interleave(n).reshape(2, 4, 4)
    h = torch.zeros(2, 16, 4, 4)
    head, info = fit_head(h, counts)
    json.dumps(info, allow_nan=False)
    assert info["class_counts"] == n.tolist() and info["fit_cells"] == 32
    assert info["initial_ce"] == pytest.approx(math.log(5))
    assert info["final_ce"] < info["initial_ce"]
    assert not head.training and all(not p.requires_grad for p in head.parameters())
    assert sum(p.numel() for p in head.parameters()) == 85
    torch.testing.assert_close(head(h)[0, :, 0, 0].softmax(0), n / n.sum(), atol=2e-5, rtol=0)


@torch.inference_mode()
def test_median_and_penalty_ties_preserve_the_declared_decisions():
    q = torch.tensor([[.5, 0, 0, 0, .5], [.1, .4, .25, .25, 0], [0., 0, 0, 0, 1.]])
    assert lower_median(q[:, :, None, None]).flatten().tolist() == [0, 1, 4]
    # Both cells have the same position scores within a cell. The second must lose positions.
    raw = {"u": torch.tensor([0., 1.]).view(2, 1, 1, 1).expand(2, 4, 1, 1),
           "h": torch.zeros(2, 16, 1, 1), "logq": q[:2, :, None, None].log()}
    head = CountHead()
    head.bias.copy_(torch.tensor([.25, 0, .5, 0, .25]).log())
    paths, (change, tie, identity) = masks(raw, head, [.99, 1., None])
    assert paths["b0"].sum(1).flatten().tolist() == [0, 4]
    assert paths["b1"].flatten(1).int().tolist() == [[0, 0, 0, 0], [1, 0, 0, 0]]
    assert paths["b2"].flatten(1).int().tolist() == [[1, 1, 0, 0]] * 2
    assert torch.equal(change, paths["b2"])
    assert torch.equal(tie, paths["b0"]) and torch.equal(identity, paths["b0"])


@torch.inference_mode()
def test_individual_inference_matches_shared_sweep_including_identity():
    model = build_model("a2").eval()
    head = CountHead()
    head.weight.normal_()
    a, b = torch.randn(2, 2, 3, 32, 32)
    raw = model(a, b)
    taus = [0., .1, .4, None]
    paths, grid = masks(raw, head, taus)
    cases = [(arm, None, result) for arm, result in paths.items()]
    cases.extend(("b3", tau, mask) for tau, mask in zip(taus, grid))
    for arm, tau, expected in cases:
        path = DecisionModel(model, head, arm, tau)
        assert (path.head is not None) == (arm == "b2" or (arm == "b3" and tau is not None))
        result = path(a, b)
        assert result.dtype == torch.bool
        assert torch.equal(result, F.pixel_shuffle(expected, 2)[:, 0])
