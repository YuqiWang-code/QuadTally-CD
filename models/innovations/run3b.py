"""Frozen A2 readouts that keep row-major position ranks and choose a count."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class CountHead(nn.Conv2d):
    def __init__(self):
        super().__init__(16, 5, 1)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)


@torch.inference_mode(False)
@torch.enable_grad()
def fit_head(h, counts, *, max_iter=50):
    """Fit unweighted multinomial regression on every frozen fit cell."""
    x = h.detach().movedim(1, -1).reshape(-1, 16).to(dtype=torch.float64, copy=True)
    labels = counts.reshape(-1, 1) == torch.arange(5, device=x.device)
    # Dense targets use the deterministic probability-target CE path on CUDA.
    y = labels.double()
    head = CountHead().to(x)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        total = x.new_zeros(())
        # One gradient per full fit split. Chunks only limit temporary storage.
        for features, target in zip(x.split(2**21), y.split(2**21)):
            logits = F.linear(features, head.weight.flatten(1), head.bias)
            loss = F.cross_entropy(logits, target, reduction="sum") / len(x)
            loss.backward()
            total += loss.detach()
        return total

    initial = float(optimizer.step(closure))
    final = float(closure())
    if not math.isfinite(final):
        raise ValueError("Non-finite fit cross-entropy")
    state = optimizer.state[head.weight]
    info = {
        "fit_cells": len(x), "class_counts": labels.sum(0).tolist(),
        "initial_ce": initial, "final_ce": final,
        "iterations": state["n_iter"], "evaluations": state["func_evals"],
        "grad_inf": max(float(p.grad.abs().max()) for p in head.parameters()), "max_iter": max_iter,
    }
    optimizer.zero_grad()
    return head.float().requires_grad_(False).eval(), info


def _ranks(u):
    return u.argsort(dim=1, descending=True, stable=True).argsort(dim=1)


def lower_median(q):
    """First K with CDF(K) >= 0.5, using deterministic additions on CUDA."""
    a, b, c, d, _ = q.unbind(1)
    ab = a + b
    abc = ab + c
    return (torch.stack((a, ab, abc, abc + d), 1) < .5).sum(1, keepdim=True)


def _gain(q, base, median):
    """Expected reduction L(base) - L(median) in absolute count error."""
    k = torch.arange(5, device=q.device).view(1, 5, 1, 1)
    return (q * ((base - k).abs() - (median - k).abs())).sum(1, keepdim=True)


def masks(raw, head, taus):
    """Share scores and ranks across B0–B2 and all B3 penalties (None keeps B0)."""
    direct = raw["u"].sigmoid() > .5
    rank = _ranks(raw["u"])
    q = head(raw["h"]).softmax(1)
    median = lower_median(q)
    paths = {"b0": direct, "b1": rank < lower_median(raw["logq"].exp()), "b2": rank < median}
    gain = _gain(q, direct.sum(1, keepdim=True), median)
    grid = [direct if tau is None else torch.where(gain > tau, paths["b2"], direct) for tau in taus]
    return paths, grid


class DecisionModel(nn.Module):
    """Single-path inference including the selected count decision and output layout."""

    def __init__(self, model, head, arm, tau=None):
        super().__init__()
        if arm not in ("b0", "b1", "b2", "b3"):
            raise ValueError(f"Unknown Run3-B arm: {arm}")
        self.model = model
        self.arm = arm
        self.tau = tau
        self.head = head if arm == "b2" or (arm == "b3" and tau is not None) else None
        self.eval()

    def forward(self, a, b):
        raw, h, *_ = self.model.position_features(a, b)
        if self.arm == "b0" or (self.arm == "b3" and self.tau is None):
            return raw[:, 0].sigmoid() > .5
        u = F.pixel_unshuffle(raw, 2)
        q = self.model.readout(u)[1].exp() if self.arm == "b1" else self.head(h).softmax(1)
        median = lower_median(q)
        selected = _ranks(u) < median
        if self.arm == "b3":
            direct = u.sigmoid() > .5
            gain = _gain(q, direct.sum(1, keepdim=True), median)
            selected = torch.where(gain > self.tau, selected, direct)
        return F.pixel_shuffle(selected, 2)[:, 0]
