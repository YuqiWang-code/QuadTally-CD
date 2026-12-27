"""Exact four-pixel marginals and cell-wise score corrections."""

import torch
from torch import nn
from torch.nn import functional as F


class JointReadout(nn.Module):
    """Enumerate the 16 states, grouped by changed-pixel count."""

    def __init__(self):
        super().__init__()
        states = (torch.arange(16)[:, None] >> torch.arange(4)) & 1
        states = states[states.sum(1).argsort()]
        self.register_buffer("states", states.float(), persistent=False)
        self.register_buffer("counts", states.sum(1), persistent=False)
        # Indices for the eight states containing / excluding each position.
        present = states.T.nonzero()[:, 1].view(4, 8)
        absent = (1 - states.T).nonzero()[:, 1].view(4, 8)
        self.register_buffer("present", present, persistent=False)
        self.register_buffer("absent", absent, persistent=False)

    def forward(self, u, beta=None):
        """Return marginal logits and log q(K). Omit beta for independent pixels."""
        with torch.autocast(device_type=u.device.type, enabled=False):
            u = u.float()
            energy = (u.movedim(1, -1) @ self.states.float().T).movedim(-1, 1)
            if beta is None:
                z = u
            else:
                zero = torch.zeros_like(u[:, :1])
                bias = torch.cat((zero, beta.float(), zero), dim=1)
                energy = energy + bias[:, self.counts]
                pos = energy[:, self.present].logsumexp(2)
                neg = energy[:, self.absent].logsumexp(2)
                z = pos - neg
            groups = energy.split((1, 4, 6, 4, 1), dim=1)
            by_count = torch.stack([g.logsumexp(1) for g in groups], dim=1)
            return z, by_count.log_softmax(1)


def mixed_probability(logq):
    return logq[:, 1:4].exp().sum(1, keepdim=True).clamp(0, 1)


def asymmetric_shift(diff, mixed, alpha=0.4):
    """Positive shifts are unrestricted; mixed cells resist downward shifts."""
    return alpha * (diff.clamp_min(0) + (1 - mixed) * diff.clamp_max(0))


class ShiftStudent(nn.Module):
    """Single-view student predicting a bounded shift from frozen A5-17 features."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(70, 8, 1), nn.SiLU(), nn.Conv2d(8, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, output):
        """Return the shift [B,1,H/2,W/2], before addition to all four scores."""
        p = F.pixel_unshuffle(output["logits"].sigmoid(), 2)
        logq = output["logq"]
        mean = p.mean(1, keepdim=True)
        mixed = mixed_probability(logq)
        features = torch.cat((
            output["h"], F.avg_pool2d(output["e"], 2), output["d"],
            mean, p.amin(1, keepdim=True), p.amax(1, keepdim=True),
            mixed, logq[:, :1].exp(), logq[:, 4:].exp(),
        ), dim=1)
        delta = 0.4 * self.net(features).tanh()
        return delta.clamp(min=-0.4 * (1 - mixed) * mean, max=0.4 * (1 - mean))
