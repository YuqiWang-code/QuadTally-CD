"""QuadTally-CD joint decoding and independent four-position control."""

import torch
from torch import nn
from torch.nn import functional as F

from .backbones import SChangerSmall
from .innovations import JointReadout, MarginCalibration, asymmetric_shift, mixed_probability
from .innovations.run4_network import BoundaryPropagation, SemanticContext


RUN4_VARIANTS = ("a2_c1", "a2_c2", "a2_c3", "a2_d", "a2_c1d", "a2_c2d", "a2_c3d")


class PositionPath(nn.Module):
    """Shared feature extraction and four-position output before count bias."""

    def __init__(self):
        super().__init__()
        self.backbone = SChangerSmall(full_resolution=False)
        self.detail = nn.Conv2d(16, 4, 1, bias=False)
        self.fusion = nn.Sequential(
            nn.Conv2d(48, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False), nn.BatchNorm2d(16), nn.SiLU(),
        )
        self.position = nn.Conv2d(16, 4, 1)
        nn.init.zeros_(self.position.weight)
        nn.init.zeros_(self.position.bias)

        self.context = None
        self.propagation = None

    def position_features(self, a, b, *, use_context=True, use_detail=True, use_affinity=True, uniform=False):
        skips, (d1, d2), maps = self.backbone.decode_features(a, b)
        e1, e2 = skips[0]
        e = (e1 - e2).abs()
        d = torch.cat(((d1 - d2).abs(), (d1 + d2) * 0.5), dim=1)
        detail = F.pixel_unshuffle(self.detail(e), 2)
        h = self.fusion(torch.cat((d, detail), dim=1))
        if self.context is not None and use_context:
            h = self.context(h, *skips[2:])
        maps = (*maps, F.pixel_shuffle(self.position(h), 2))
        raw = self.backbone.head6(torch.cat(maps, dim=1))
        if self.propagation is not None and use_detail:
            raw = self.propagation(e1, e2, raw, use_affinity=use_affinity, uniform=uniform)
        return raw, h, maps, e, d


class QuadTallyCD(PositionPath):
    def __init__(self, variant="a5"):
        if variant not in ("a2", "a5", "a5_17", *RUN4_VARIANTS):
            raise ValueError(f"Unknown QuadTally-CD variant: {variant}")
        super().__init__()
        self.variant = variant
        self.count = nn.Conv2d(16, 3, 1) if variant in ("a5", "a5_17") else None
        if self.count is not None:
            nn.init.zeros_(self.count.weight)
            nn.init.zeros_(self.count.bias)
        self.readout = JointReadout()
        self.calibration = MarginCalibration() if variant == "a5_17" else None
        if variant in RUN4_VARIANTS:
            # Seed D independently of C's depth and preserve the parent's DropPath stream.
            with torch.random.fork_rng(devices=[]):
                detail_seed = torch.randint(2**31, ()).item()
                mode = variant.removeprefix("a2_").removesuffix("d")
                if mode:
                    self.context = SemanticContext(mode)
                if variant.endswith("d"):
                    torch.default_generator.manual_seed(detail_seed)
                    self.propagation = BoundaryPropagation()

    def forward(self, a, b):
        raw, h, maps, e, d = self.position_features(a, b)
        u = F.pixel_unshuffle(raw, 2)
        z, logq = self.readout(u, self.count(h) if self.count is not None else None)
        corrected = self.calibration(h, z) if self.calibration is not None else z
        return {
            "logits": F.pixel_shuffle(corrected, 2), "maps": maps, "logq": logq,
            "u": u, "z": z, "h": h, "e": e, "d": d,
        }

    def dual_view_scores(self, a, b, alpha=0.4):
        """Return full-resolution ranking scores, which may exceed [0,1]."""
        return self.paired_view_scores(a, b, alpha)[1]

    @torch.inference_mode()
    def paired_view_scores(self, a, b, alpha=0.4):
        """Return original scores, corrected scores and the per-cell view difference."""
        if self.training:
            raise RuntimeError("Call eval() before dual-view inference")
        original = self(a, b)
        p = original["logits"].sigmoid()
        mixed = mixed_probability(original["logq"])
        flipped = self(a.flip(-1), b.flip(-1))["logits"].sigmoid().flip(-1)
        diff = F.avg_pool2d(flipped, 2) - F.avg_pool2d(p, 2)
        shift = asymmetric_shift(diff, mixed, alpha)
        return p, p + F.interpolate(shift, scale_factor=2, mode="nearest"), diff
