import itertools

import pytest
import torch
from torch.nn import functional as F

from models.innovations import (
    JointReadout, MarginCalibration, ShiftStudent, asymmetric_shift, fit_calibration,
)
from models.innovations.calibration import _calibration_sets
from models.losses import change_loss
from models.quad_tally_cd import QuadTallyCD


def test_readout_matches_enumeration_and_independent_limit():
    u = torch.tensor([[0.1, 1.0, -0.7, -1.5], [2.0, -0.4, 0.0, 0.5]])
    beta = torch.tensor([[0.3, 1.5, -0.8], [-2.0, 1.2, 0.2]])
    states = torch.tensor(list(itertools.product([0., 1.], repeat=4)))
    counts = states.sum(1).long()
    joint = (u @ states.T + F.pad(beta, (1, 1))[:, counts]).softmax(1)
    readout = JointReadout()
    z, logq = readout(u[:, :, None, None], beta[:, :, None, None])
    torch.testing.assert_close(z[:, :, 0, 0].sigmoid(), joint @ states)
    torch.testing.assert_close(logq[:, :, 0, 0].exp(), joint @ F.one_hot(counts, 5).float())
    z0, logq0 = readout(u[:, :, None, None], torch.zeros_like(beta[:, :, None, None]))
    z2, logq2 = readout(u[:, :, None, None])
    torch.testing.assert_close(z0, z2)
    torch.testing.assert_close(logq0, logq2)


def test_count_loss_handles_all_sixteen_masks_and_empty_mixed_group():
    masks = torch.tensor(list(itertools.product([0., 1.], repeat=4))).view(16, 4, 1, 1)
    y = F.pixel_shuffle(masks, 2).squeeze(1)
    logits = torch.zeros_like(y[:, None])
    output = {"logits": logits, "maps": (logits,) * 5}
    segmentation = change_loss(output, y)
    output["logq"] = F.one_hot(masks.sum(1).long(), 5).movedim(-1, 1).float().log_softmax(1)
    expected = -output["logq"][0, 0, 0, 0]
    torch.testing.assert_close(change_loss(output, y), segmentation + 0.3 * expected)
    y.zero_()
    torch.testing.assert_close(change_loss(output, y), change_loss(output, y, mixed_weight=0))


@pytest.mark.parametrize("variant,params", [("a2", 593076), ("a5", 593127), ("a5_17", 593144)])
def test_light_heads(variant, params):
    model = QuadTallyCD(variant).eval()
    assert sum(p.numel() for p in model.parameters()) == params
    a, b = torch.randn(2, 2, 3, 32, 48)
    output = model(a, b)
    assert output["logits"].shape == (2, 1, 32, 48)
    assert len(output["maps"]) == 5
    torch.testing.assert_close(output["logits"], F.pixel_shuffle(output["u"], 2))
    if variant == "a5":
        loss = change_loss(output, torch.randint(0, 2, (2, 32, 48)))
        loss.backward()
        for layer in (model.count, model.position):
            assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0
    if variant == "a5_17":
        student = ShiftStudent()
        assert sum(p.numel() for p in student.parameters()) == 577
        assert student(output).count_nonzero() == 0
        scores = model.dual_view_scores(a, b)
        delta = F.pixel_unshuffle(scores - output["logits"].sigmoid(), 2)
        torch.testing.assert_close(delta, delta[:, :1].expand_as(delta))


def test_calibration_protects_lowest_margin_per_count_and_only_lowers_scores():
    u = torch.tensor([[-0.3, 0., 0., 0.], [0.4, 0., 0., 0.], [0.8, 0., 0., 0.]])
    z = torch.tensor([[0.6, 0., 0., 0.], [0.1, 0., 0., 0.], [0.8, 0., 0., 0.]])
    y = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    h = torch.eye(16)[:3]
    assert _calibration_sets(u, z, y)[-1].nonzero().tolist() == [[1, 0]]
    calibration = MarginCalibration()
    calibration.install(fit_calibration(h, u, z, y), strength=1.)
    corrected = calibration(h[:, :, None, None], z[:, :, None, None])[:, :, 0, 0]
    assert (corrected <= z).all()
    assert corrected[2, 0] < z[2, 0] and corrected[1, 0] > 0


def test_mixed_cells_resist_negative_shifts_only():
    shifts = asymmetric_shift(torch.tensor([-0.2, -0.2, 0.2]), torch.tensor([0.9, 0.1, 0.9]))
    torch.testing.assert_close(shifts, torch.tensor([-0.008, -0.072, 0.08]))
