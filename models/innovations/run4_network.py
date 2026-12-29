"""Run4-A semantic modulation and edge-aware probability propagation."""

import torch
from torch import nn

from ..backbones.schanger import ConvBN, _upsample
from .run4a import ContextBlock


def _evidence(a, b):
    return torch.cat(((a - b).abs(), (a + b) * 0.5), dim=1)


class SemanticContext(nn.Module):
    """C1 adds context, C2 modulates local features, C3 also reads E3."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.deep = nn.Sequential(
            ConvBN(96, 32, 1), *(ContextBlock(32) for _ in range(3)),
            ConvBN(32, 16, 1, activate=False),
        )
        self.skip = ConvBN(96, 16, 1)
        self.fuse = nn.Sequential(ContextBlock(16), ContextBlock(16))
        self.out = nn.Conv2d(16, 16, 1, bias=False)
        # The zero-initialized position head preserves the initial masks and logits.
        # A small identity here lets semantic features learn on the next update.
        with torch.no_grad():
            nn.init.dirac_(self.out.weight)
            self.out.weight.mul_(0.1)
        self.fine = ConvBN(80, 16, 1) if mode == "c3" else None

    def forward(self, h, e3, e4, e5):
        deep = self.deep(_evidence(*e5))
        skip = self.skip(_evidence(*e4))
        context = self.fuse(skip + _upsample(deep, skip.shape[-2:]))
        field = _upsample(self.out(context), h.shape[-2:])
        if self.fine is not None:
            # Keep the E4/E5 sampling grid identical to C2. E3 uses the same projection.
            fine = self.fine(_evidence(*e3))
            field = field + _upsample(self.out(fine), h.shape[-2:])
        field = 0.5 * field.tanh()
        return h + field if self.mode == "c1" else h * (1 + field)


def _neighbors(x):
    """Replicate edge pixels using views and concatenation for deterministic CUDA backward."""
    h, w = x.shape[-2:]
    rows = torch.cat((x[:, :, :1], x, x[:, :, -1:]), dim=2)
    grid = torch.cat((rows[..., :1], rows, rows[..., -1:]), dim=3)
    return torch.stack([grid[:, :, i:i+h, j:j+w] for i in range(3) for j in range(3)
                        if (i, j) != (1, 1)], dim=2)


class BoundaryPropagation(nn.Module):
    """D: use both dates' spatial contrasts to attenuate each symmetric neighbor weight."""

    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(16, 2, 1, bias=False)
        self.strength = nn.Conv2d(17, 1, 1)
        nn.init.zeros_(self.strength.weight)
        nn.init.zeros_(self.strength.bias)

    def weights(self, a, b, p, *, use_affinity=True):
        s = self.strength(torch.cat(((a - b).abs(), (2 * p - 1).abs()), dim=1))
        pair = (s + _neighbors(s).squeeze(1)) * 0.5
        # Choose the right subgradient of |x| at zero so the identity start can learn.
        magnitude = torch.where(pair >= 0, pair, -pair)
        weight = 0.25 * magnitude.tanh()
        if use_affinity:
            features = torch.cat((self.project(a), self.project(b)), dim=1)
            distance = (_neighbors(features) - features.unsqueeze(2)).abs().mean(1)
            weight = weight / (1 + distance)
        return weight

    def forward(self, a, b, raw, *, use_affinity=True, uniform=False):
        p = raw.sigmoid()
        weights = self.weights(a, b, p, use_affinity=use_affinity)
        if uniform:
            # Preserve each center's total strength, remove directional allocation.
            weights = weights.mean(dim=1, keepdim=True)
        delta = (weights * (_neighbors(p).squeeze(1) - p)).sum(1, keepdim=True)
        return raw + delta.tanh()


@torch.inference_mode()
def branch_activity(model, batch, device):
    """Measure each branch on the latest training batch without updating BN or drawing new samples."""
    a, b, target = (t.to(device) for t in batch)
    model.eval()
    full = model.position_features(a, b)[0][:, 0]
    mask = full.sigmoid() > .5
    activity = {}
    for name, module in (("context", model.context), ("detail", model.propagation)):
        if module is None:
            continue
        off = model.position_features(a, b, **{"use_" + name: False})[0][:, 0]
        flipped = mask != (off.sigmoid() > .5)
        activity[name] = {
            "mean_abs_logit_delta": (full - off).abs().mean().item(),
            "corrected": (flipped & (mask == target.bool())).sum().item(),
            "broken": (flipped & (mask != target.bool())).sum().item(),
        }
    model.train()
    return activity
