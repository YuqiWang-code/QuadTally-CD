"""Fit the A5 mixed-cell gate on fit sources and lock readout strengths on dev."""

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.data import ChangeDataset
from models.data.split import levir_partition
from models.innovations.run2a import FrozenReadout, cell_gate, interpolate_logits
from models.metrics import ChangeMetrics


@torch.no_grad()
def _fit_cells(model, loader, device):
    offset = 0
    for a, b, target in loader:
        _, h, *_ = model.position_features(a.to(device), b.to(device))
        k = F.pixel_unshuffle(target[:, None].to(device), 2).sum(1)
        if not offset:
            n = len(loader.dataset) * k.shape[1] * k.shape[2]
            features = torch.empty(n, h.shape[1], dtype=torch.float64, device=device)
            labels = torch.empty(n, dtype=torch.float64, device=device)
        rows = slice(offset, offset + k.numel())
        features[rows] = h.movedim(1, -1).reshape(-1, h.shape[1])
        labels[rows] = ((k > 0) & (k < 4)).flatten()
        offset += k.numel()
    if not offset:
        raise ValueError("The LEVIR fit partition is empty")
    return features, labels


@torch.enable_grad()
def _fit_gate(features, mixed, settings):
    """Class-balanced logistic regression on frozen cell features."""
    positive = int(mixed.sum())
    negative = len(mixed) - positive
    if not positive or not negative:
        raise ValueError("Gate fitting requires both pure and mixed cells")
    weights = torch.where(mixed.bool(), mixed.new_tensor(.5 / positive), mixed.new_tensor(.5 / negative))
    coeff = features.new_zeros(features.shape[1] + 1, requires_grad=True)
    optimizer = torch.optim.LBFGS([coeff], max_iter=settings["gate_max_iter"], line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = features @ coeff[:-1] + coeff[-1]
        loss = F.binary_cross_entropy_with_logits(logits, mixed, weight=weights, reduction="sum")
        loss = loss + settings["gate_l2"] * coeff[:-1].square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return coeff.detach().float().tolist(), positive


@torch.no_grad()
def _select_strengths(batches, projection, strengths):
    candidates = sorted(strengths)
    if candidates[0] != 0 or candidates[-1] != 1:
        raise ValueError("Readout strengths must span [0, 1] with both endpoints")
    metrics = {name: [ChangeMetrics() for _ in candidates] for name in ("a5_lambda", "a5_gate")}
    for output, target in batches:
        gate = projection(output["h"]).sigmoid()
        for name, weight in (("a5_lambda", None), ("a5_gate", gate)):
            for strength, meter in zip(candidates, metrics[name]):
                z = interpolate_logits(output["u"], output["z"], strength, weight)
                meter.update(F.pixel_shuffle(z, 2)[:, 0].sigmoid() > .5, target)
    rows = [{"strength": value, **{key: meters[i].compute()["f1"] for key, meters in metrics.items()}}
            for i, value in enumerate(candidates)]
    result = {"dev_grid": rows}
    for name in metrics:
        best = max(rows, key=lambda row: row[name])
        result[name] = {"strength": best["strength"], "dev_f1": best[name]}
    return result


def load_readouts(model, metadata):
    """Reconstruct the three evaluation paths from a fixed A5 and its locked settings."""
    if model.variant != "a5":
        raise ValueError("Run2-A readouts require the uncalibrated A5 checkpoint")
    return {
        "a5_beta0": FrozenReadout(model, 0),
        "a5_lambda": FrozenReadout(model, metadata["a5_lambda"]["strength"]),
        "a5_gate": FrozenReadout(model, metadata["a5_gate"]["strength"], metadata["gate_weights"]),
    }


@torch.inference_mode(False)
def fit_readouts(model, data_root, normalization, settings, device, batch_size):
    if model.variant != "a5" or model.training:
        raise ValueError("Use a frozen A5 in evaluation mode")
    data = ChangeDataset(data_root, "LEVIR-CD-256", "train", normalization=normalization)
    data.train = False
    parts = levir_partition(data.names)
    data.names = parts["fit"]
    features, labels = _fit_cells(model, DataLoader(data, batch_size=batch_size), device)
    coefficients, positive = _fit_gate(features, labels, settings)
    metadata = {"fit_images": len(parts["fit"]), "dev_images": len(parts["dev"]),
                "fit_cells": len(labels), "fit_mixed_cells": positive, "gate_weights": coefficients}
    del features, labels
    data.names = parts["dev"]

    def dev_batches():
        for a, b, target in DataLoader(data, batch_size=batch_size):
            yield model(a.to(device), b.to(device)), target.to(device)

    projection = cell_gate(coefficients).to(device)
    metadata.update(_select_strengths(dev_batches(), projection, settings["strengths"]))
    return load_readouts(model, metadata), metadata
