"""A5-17 calibration on held-out training images."""

import torch
from torch import nn


class MarginCalibration(nn.Module):
    """A frozen 16→1 projection. Its coefficients include the selected strength."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(16, 1, 1).requires_grad_(False)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    @torch.no_grad()
    def install(self, coefficients, strength):
        scaled = coefficients * strength
        self.projection.weight.copy_(scaled[:16].view(1, 16, 1, 1))
        self.projection.bias.copy_(scaled[16:])

    def forward(self, h, z):
        return z - self.projection(h).clamp(0, 2)


def _calibration_sets(u, z, y):
    k = y.sum(1, keepdim=True)
    active = (z > 0) & (z <= 2)
    mixed = active & y.bool() & (k > 0) & (k < 4)
    fragile = torch.zeros_like(mixed, memory_format=torch.contiguous_format)
    for level in (1, 2, 3):
        candidates = (mixed & (k == level)).flatten().nonzero().flatten()
        n = int((u.flatten()[candidates] <= 0).sum())
        if n:
            lowest = z.flatten()[candidates].topk(n, largest=False).indices
            fragile.view(-1)[candidates[lowest]] = True
    return active & (k == 0), mixed, active & (k == 4), fragile


def fit_calibration(h, u, z, y):
    """Fit raw coefficients on all held-out cells at once.

    h is [N,16]. u, z and binary labels y are [N,4] in PixelUnshuffle order.
    Select strength on a separate split before calling MarginCalibration.install.
    """
    groups = _calibration_sets(u.detach(), z.detach(), y)
    # Only active pixels contribute. The fragile subset gets additional weight.
    samples = []
    for mask, weight in zip(groups, (1, 4, 4, 8)):
        row, col = mask.nonzero(as_tuple=True)
        samples.append((h.detach()[row].double(), z.detach()[row, col].double(), weight))

    w = torch.zeros(17, dtype=torch.float64, device=h.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = 0.01 * w.square().sum()
        for index, (features, margins, weight) in enumerate(samples):
            if margins.numel():
                a = features @ w[:16] + w[16]
                violation = margins - a if index == 0 else a - 0.8 * margins
                loss = loss + weight * violation.relu().square().mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach()
