"""Frozen position, constant-strength and spatially gated A5 readouts."""

import torch
from torch import nn
from torch.nn import functional as F

from ..quad_tally_cd import PositionPath
from .quad import JointReadout


def cell_gate(coefficients):
    """Fit coefficients are ordered as 16 feature weights followed by the bias."""
    projection = nn.Conv2d(16, 1, 1).requires_grad_(False)
    values = torch.tensor(coefficients, dtype=projection.weight.dtype)
    projection.weight.copy_(values[:16].reshape(1, 16, 1, 1))
    projection.bias.copy_(values[16:])
    return projection


def interpolate_logits(u, z, strength, gate=None):
    if strength == 0:
        return u
    if gate is None:
        return z if strength == 1 else torch.lerp(u, z, strength)
    return torch.lerp(u, z, strength * gate)


class FrozenReadout(PositionPath):
    """A zero strength removes both count prediction and 16-state decoding."""

    def __init__(self, model, strength, coefficients=None):
        super().__init__()
        self.strength = strength
        if strength:
            self.count = nn.Conv2d(16, 3, 1)
            self.readout = JointReadout()
        source = model.state_dict()
        self.load_state_dict({key: source[key] for key in self.state_dict()})
        self.gate = cell_gate(coefficients) if strength and coefficients is not None else None
        self.to(next(model.parameters()).device).requires_grad_(False).eval()

    def forward(self, a, b):
        raw, h, *_ = self.position_features(a, b)
        if not self.strength:
            return {"logits": raw}
        u = F.pixel_unshuffle(raw, 2)
        z, _ = self.readout(u, self.count(h))
        gate = self.gate(h).sigmoid() if self.gate is not None else None
        result = interpolate_logits(u, z, self.strength, gate)
        return {"logits": F.pixel_shuffle(result, 2)}
