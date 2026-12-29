"""Run4-A candidate branches for common and relative four-position corrections."""

import torch
from torch import nn
from torch.nn import functional as F

from ..backbones.schanger import ConvBN, _upsample


def paired_evidence(a, b, *, match=True):
    """Compare local matching with a same-width, same-coordinate magnitude control."""
    x, y = F.normalize(a, dim=1), F.normalize(b, dim=1)
    same = (x * y).sum(1, keepdim=True)
    common = ((a - b).abs(), (a + b) * 0.5, 1 - same)
    if not match:
        na, nb = a.norm(dim=1, keepdim=True), b.norm(dim=1, keepdim=True)
        return torch.cat((*common, (na - nb).abs() / (na + nb + 1e-6)), dim=1)
    height, width = a.shape[-2:]
    valid = F.unfold(a.new_ones(1, 1, height, width), 3, padding=1).bool()

    def best(query, source):
        patches = F.unfold(source, 3, padding=1).unflatten(1, (a.size(1), 9))
        scores = (query.flatten(2).unsqueeze(2) * patches).sum(1)
        return scores.masked_fill(~valid, -torch.inf).amax(1).view_as(same)

    gain = (best(x, y) + best(y, x)) * 0.5 - same
    return torch.cat((*common, gain), dim=1)


class ContextBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        hidden = width * 2
        self.branch = nn.Sequential(
            ConvBN(width, hidden, 1),
            ConvBN(hidden, hidden, 3, groups=hidden),
            ConvBN(hidden, width, 1, activate=False),
        )

    def forward(self, x):
        return x + self.branch(x)


class CellContext(nn.Module):
    """C: predict one shared logit shift per 2x2 cell from paired E4 and E5."""

    def __init__(self, mode="match"):
        super().__init__()
        channels = {"match": 1, "colocated": 1, "phase": 16, "feedback": 2,
                    "bounded": 1, "compact": 1, "compact_bounded": 1}
        self.mode = mode
        width = 16 if mode in ("compact", "compact_bounded") else 96
        self.deep = nn.Sequential(ConvBN(98, 2 * width, 1), *(ContextBlock(2 * width) for _ in range(3)),
                                  ConvBN(2 * width, width, 1, activate=False))
        self.skip = ConvBN(98, width, 1)
        self.fuse = nn.Sequential(ContextBlock(width), ContextBlock(width))
        self.out = nn.Conv2d(width, channels[mode], 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, e4, e5, cell_size, u=None):
        coarse = self.deep(paired_evidence(*e5, match=self.mode != "colocated"))
        fine = self.skip(paired_evidence(*e4, match=self.mode != "colocated"))
        fused = self.fuse(fine + _upsample(coarse, fine.shape[-2:]))
        fields = self.out(fused)
        if self.mode == "phase":
            return F.pixel_shuffle(fields, 4)
        fields = _upsample(fields, cell_size)
        if self.mode in ("bounded", "compact_bounded"):
            return fields.tanh()
        if self.mode == "feedback":
            # Interpolate two context decisions using the parent's cell evidence.
            background, change = fields.chunk(2, dim=1)
            return background + u.sigmoid().mean(1, keepdim=True) * (change - background)
        return fields


class BoundaryDetail(nn.Module):
    """D: compare neighboring pixels across cells and redistribute logits within a cell."""

    def __init__(self, mode="range_centered"):
        super().__init__()
        self.rule, self.center = {
            "range_centered": ("range", True), "centered": ("free", True),
            "range": ("range", False), "free": ("free", False),
            "directional": ("directional", False), "directional_centered": ("directional", True),
            "isotropic": ("isotropic", False),
        }[mode]
        self.shallow = nn.Conv2d(16, 8, 1, bias=False)
        self.detail = nn.Conv2d(16, 32, 1, bias=False)
        self.fuse = nn.Sequential(ConvBN(19, 16, 1), ConvBN(16, 16, 3, groups=16))
        self.out = nn.Conv2d(16, 8 if self.rule == "directional" else 1, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, e, h, u):
        p = F.pixel_shuffle(u.sigmoid(), 2)
        up = F.max_pool2d(p, 3, 1, 1) - p
        down = p + F.max_pool2d(-p, 3, 1, 1)
        features = torch.cat((self.shallow(e), F.pixel_shuffle(self.detail(h), 2), p, up, down), 1)
        response = self.out(self.fuse(features))
        if self.rule in ("directional", "isotropic"):
            # Repeated edge values keep constant fields unchanged even at tile borders.
            neighbors = F.unfold(F.pad(p, (1, 1, 1, 1), mode="replicate"), 3)
            ring = torch.cat((neighbors[:, :4], neighbors[:, 5:]), 1).view(p.size(0), 8, *p.shape[-2:])
            response = (response * (ring - p)).sum(1, keepdim=True)
        delta = response.tanh()
        if self.rule == "range":
            delta = delta * (up + down)
        cells = F.pixel_unshuffle(delta, 2)
        return cells - cells.mean(1, keepdim=True) if self.center else cells
