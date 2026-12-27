"""Count parameter elements and convolution MACs for one image pair."""

import argparse
import math

import torch
from torch import nn

from .model import TRAIN_VARIANTS, build_model


@torch.inference_mode()
def complexity(model, size=256):
    macs = 0

    def count(module, inputs, output):
        nonlocal macs
        macs += output.numel() * math.prod(module.kernel_size) * module.in_channels // module.groups

    handles = [layer.register_forward_hook(count) for layer in model.modules() if isinstance(layer, nn.Conv2d)]
    training = model.training
    try:
        x = torch.zeros(1, 3, size, size, device=next(model.parameters()).device)
        model.eval()(x, x)
    finally:
        model.train(training)
        for handle in handles:
            handle.remove()
    return {"parameters": sum(p.numel() for p in model.parameters()), "conv_macs": macs, "size": size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for variant in (*TRAIN_VARIANTS, "a5_17"):
        print(variant, complexity(build_model(variant), args.size))
