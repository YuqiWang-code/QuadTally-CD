"""Restore a trained model with the data statistics used for its run."""

import torch

from .model import build_model


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["variant"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint
