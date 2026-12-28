"""Separate a shared cell shift from the relative four-position correction."""

from torch import nn
from torch.nn import functional as F


def center_correction(u, z):
    return z - (z - u).mean(dim=1, keepdim=True)


class CenteredReadout(nn.Module):
    """Keep the position-only mean logit and the joint pairwise differences."""

    def __init__(self, joint):
        super().__init__()
        self.joint = joint

    def forward(self, a, b):
        result = self.joint(a, b)
        return {"logits": F.pixel_shuffle(center_correction(result["u"], result["z"]), 2)}
