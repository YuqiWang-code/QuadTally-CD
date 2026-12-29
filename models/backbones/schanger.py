"""SChanger-small for paired RGB change detection.

SChanger by Ziyu Zhou et al., IEEE JSTARS 2025, doi:10.1109/JSTARS.2025.3555849.
https://github.com/zhouziyu-cn/SChanger · Copyright (c) Ziyu Zhou.
Apache-2.0, see LICENSE-SChanger.txt. This implementation exposes the fourth
decoder stage and supports removing the full-resolution path for QuadTally-CD.
"""

from contextlib import contextmanager, nullcontext
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class ConvBN(nn.Module):
    def __init__(self, cin, cout, kernel, *, groups=1, eps=1e-3, activate=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, padding=kernel // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=eps)
        self.act = nn.SiLU() if activate else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SqueezeExcite(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.conv_reduce = nn.Conv2d(channels, hidden, 1)
        self.conv_expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3), keepdim=True)
        return x * self.conv_expand(F.silu(self.conv_reduce(pooled))).sigmoid()


class DropPath(nn.Module):
    def forward(self, x):
        if not self.training:
            return x
        mask = torch.rand((x.shape[0], 1, 1, 1), dtype=x.dtype, device=x.device)
        return (x / 0.8) * (mask + 0.8).floor()


class LFTM(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        width = 6 * cin
        self.expand_conv = ConvBN(cin, width, 1)
        self.dwconv = ConvBN(width, width, 3, groups=width)
        self.se = SqueezeExcite(width, cin // 4)
        self.project_conv = ConvBN(width, cout, 1, activate=False)
        self.skip = DropPath() if cin == cout else None

    def forward(self, x):
        h = self.dwconv(self.expand_conv(x))
        h = self.project_conv(self.se(h))
        return h if self.skip is None else x + self.skip(h)


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        centered = x - x.mean(dim=1, keepdim=True)
        variance = centered.square().mean(dim=1, keepdim=True)
        normalized = centered / (variance + self.eps).sqrt()
        return normalized * self.weight[:, None, None] + self.bias[:, None, None]


class TemporalFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.diff = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1),
            ChannelNorm(channels, eps=1e-6),
            nn.GELU(),
        )

    def forward(self, pair):
        return self.diff(torch.cat(pair, dim=1))


class SpatialGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.diff = TemporalFusion(channels)
        self.conv0 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.conv_spatial = nn.Conv2d(channels, channels, 7, padding=9, dilation=3, groups=channels)
        self.conv1 = nn.Conv2d(channels, channels, 1)

    def forward(self, pair):
        h = self.conv0(self.diff(pair))
        return self.conv1(self.conv_spatial(h))


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj_1 = nn.Conv2d(channels, channels, 1)
        self.spatial_gating_unit = SpatialGate(channels)
        self.proj_2 = nn.Conv2d(channels, channels, 1)

    def forward(self, pair):
        values = tuple(F.gelu(self.proj_1(x)) for x in pair)
        gate = self.spatial_gating_unit(values)
        return tuple(x + self.proj_2(v * gate) for x, v in zip(pair, values))


class SpatialMLP(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels * 4
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.dwconv = nn.Sequential()
        self.dwconv.add_module("dwconv", nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden))
        self.fc2 = nn.Conv2d(hidden, channels, 1)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        h = F.gelu(self.dwconv(self.fc1(x)))
        return self.drop(self.fc2(self.drop(h)))


class SCAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(channels)
        self.attn = Attention(channels)
        self.norm2 = nn.BatchNorm2d(channels)
        self.mlp = SpatialMLP(channels)
        self.layer_scale_1 = nn.Parameter(torch.full((channels,), 0.01))
        self.layer_scale_2 = nn.Parameter(torch.full((channels,), 0.01))
        self.drop = DropPath()

    def forward(self, pair):
        attended = self.attn(tuple(self.norm1(x) for x in pair))
        scale1 = self.layer_scale_1[:, None, None]
        scale2 = self.layer_scale_2[:, None, None]
        mixed = tuple(x + self.drop(scale1 * y) for x, y in zip(pair, attended))
        return tuple(x + self.drop(scale2 * self.mlp(self.norm2(x))) for x in mixed)


class Head(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, kernel, padding=kernel // 2)

    def forward(self, x):
        return self.conv(x)


@contextmanager
def _recompute_batch_stats(block):
    """Recompute with batch statistics, keeping just the original updates to running buffers."""
    buffers = []
    try:
        for layer in block.modules():
            if isinstance(layer, nn.BatchNorm2d):
                buffers.append((layer, layer.running_mean, layer.running_var, layer.num_batches_tracked))
                layer.running_mean = layer.running_mean.clone()
                layer.running_var = layer.running_var.clone()
                layer.num_batches_tracked = layer.num_batches_tracked.clone()
        yield
    finally:
        for layer, mean, var, tracked in buffers:
            layer.running_mean, layer.running_var, layer.num_batches_tracked = mean, var, tracked


def _checkpoint_block(block, x):
    return checkpoint(block, x, use_reentrant=False, preserve_rng_state=True,
                      context_fn=lambda: (nullcontext(), _recompute_batch_stats(block)))


def _map_pair(blocks, pair, recompute=False):
    # Each date uses its own batch statistics and the same convolution weights.
    for block in blocks:
        if recompute and block.training and torch.is_grad_enabled():
            pair = (_checkpoint_block(block, pair[0]), _checkpoint_block(block, pair[1]))
        else:
            pair = (block(pair[0]), block(pair[1]))
    return pair


def _linear_axis(x, dim, length):
    """Separable align_corners=True interpolation with deterministic gradients."""
    n = x.size(dim)
    if n == length:
        return x
    pos = torch.arange(length, device=x.device, dtype=x.dtype) * ((n - 1) / max(length - 1, 1))
    left = pos.long()
    shape = [1] * x.ndim
    shape[dim] = length
    return torch.lerp(x.index_select(dim, left), x.index_select(dim, (left + 1).clamp_max(n - 1)),
                      (pos - left).view(shape))


def _upsample(x, size):
    # Native CUDA bilinear backward may use unordered atomic additions.
    if torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled() and x.requires_grad:
        return _linear_axis(_linear_axis(x, -1, size[1]), -2, size[0])
    return F.interpolate(x, size=size, mode="bilinear", align_corners=True)


class SChangerSmall(nn.Module):
    """A0 with five decoder stages, A1 with four, or a shared trunk for A2/A5."""

    def __init__(self, full_resolution=True, fusion_channels=5):
        super().__init__()
        if fusion_channels not in (4, 5) or (full_resolution and fusion_channels != 5):
            raise ValueError("Only a four-stage decoder can use four-channel fusion")
        self.full_resolution = full_resolution
        self.recompute_high_res = False
        widths = (8, 16, 32, 40, 48, 48)
        self.conv_1 = ConvBN(3, widths[0], 3, eps=1e-5)
        # Preserve checkpoint names for every retained encoder, skip and decoder.
        for i, (cin, cout) in enumerate(zip(widths, widths[1:]), 1):
            self.add_module(f"encoder{i}", nn.Sequential(LFTM(cin, cout), LFTM(cout, cout)))
        for i in range(1, 6 if full_resolution else 5):
            cin, cout = widths[-i], widths[-i - 1]
            self.add_module(f"Bi{i}", nn.Sequential(SCAM(cin)))
            self.add_module(f"decoder{i}", nn.Sequential(LFTM(cin, cin), LFTM(cin, cout)))
            self.add_module(f"head{i}", nn.Sequential(TemporalFusion(cout), Head(cout, 3)))
        self.head6 = nn.Sequential(Head(fusion_channels, 1))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                fan_out = math.prod(module.kernel_size) * module.out_channels // module.groups
                nn.init.normal_(module.weight, std=math.sqrt(2 / fan_out))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def load_pretrained(self, path):
        """Initialize all retained single-date layers from schanger_small_pretrain.pth."""
        state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        if any(".diff." in key for key in state):
            raise ValueError("Expected single-date IAILD initialization, got paired detection weights")
        if not self.full_resolution:
            state = {k: v for k, v in state.items() if not k.startswith(("Bi5.", "decoder5.", "head5."))}
        if self.head6[0].conv.in_channels == 4:
            state["head6.0.conv.weight"] = state["head6.0.conv.weight"][:, :4]
        missing, extra = self.load_state_dict(state, strict=False)
        missing = [key for key in missing if ".diff." not in key]
        if missing or extra:
            raise ValueError(f"IAILD layer mismatch: missing={missing}, unexpected={extra}")
        return {
            "loaded_keys": len(state),
            "loaded_params": sum(p.numel() for name, p in self.named_parameters() if name in state),
        }

    def _decode(self, stage, skip, coarse, image_size):
        interaction = getattr(self, f"Bi{stage}")
        if self.recompute_high_res and stage >= 4 and self.training and torch.is_grad_enabled():
            pair = _checkpoint_block(interaction, skip)
        else:
            pair = interaction(skip)
        if coarse is not None:
            pair = tuple(s + _upsample(d, s.shape[-2:]) for s, d in zip(pair, coarse))
        pair = _map_pair(getattr(self, f"decoder{stage}"), pair, self.recompute_high_res and stage >= 4)
        logits = getattr(self, f"head{stage}")(pair)
        return pair, _upsample(logits, image_size)

    def decode_features(self, a, b):
        """Return paired encoder features, fourth-stage decoder features and maps m1…m4."""
        pair = self.conv_1(a), self.conv_1(b)
        skips = []
        for stage in range(1, 6):
            if stage > 1:
                pair = tuple(F.max_pool2d(x, 2) for x in pair)
            pair = _map_pair(getattr(self, f"encoder{stage}"), pair, self.recompute_high_res and stage <= 2)
            skips.append(pair)
        maps, coarse = [], None
        for stage in range(1, 5):
            coarse, logits = self._decode(stage, skips[-stage], coarse, a.shape[-2:])
            maps.append(logits)
        return skips, coarse, tuple(maps)

    def forward_features(self, a, b):
        """Return full-resolution E1/E2, half-resolution D1/D2 and maps m1…m4."""
        skips, coarse, maps = self.decode_features(a, b)
        return *skips[0], *coarse, maps

    def forward(self, a, b):
        e1, e2, d1, d2, maps = self.forward_features(a, b)
        if self.full_resolution:
            _, fifth = self._decode(5, (e1, e2), (d1, d2), a.shape[-2:])
            maps += (fifth,)
        elif self.head6[0].conv.in_channels == 5:
            raise RuntimeError("Use forward_features with the QuadTally-CD fifth map")
        return self.head6(torch.cat(maps, dim=1)), maps
