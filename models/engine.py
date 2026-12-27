"""Step-based optimization and split-wide validation."""

import math

import torch

from .losses import change_loss
from .metrics import ChangeMetrics
from .model import predict


def learning_rate(step, steps, warmup, peak):
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (steps - warmup)
    return peak * (1 + math.cos(math.pi * progress)) / 2


def train_batch(model, batch, optimizer, device, lr, mixed_weight):
    a, b, target = (item.to(device, non_blocking=True) for item in batch)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    output = predict(model, a, b)
    loss = change_loss(output, target, mixed_weight=mixed_weight)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.inference_mode()
def evaluate(model, loader, device, threshold=0.5, dual_view=False):
    model.eval()
    metrics = ChangeMetrics()
    for batch in loader:
        a, b, target = (item.to(device, non_blocking=True) for item in batch)
        if dual_view:
            scores = model.dual_view_scores(a, b)
        else:
            scores = predict(model, a, b)["logits"].sigmoid()
        metrics.update(scores[:, 0] > threshold, target)
    return metrics.compute()
