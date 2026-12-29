"""Run3-C paired count readouts for the low and intermediate A2 checkpoints."""

import torch
from torch.nn import functional as F

from models.complexity import complexity
from models.innovations.run3b import DecisionModel, _ranks, lower_median
from models.model import predict
from tools.benchmark import measure
from tools.run3b_eval import evaluate

CONTROLS = ("a0", "a1", "a2_off", "a2_on", "a5_beta0_on")
SHARED = ("a1", "a2_on")


def _predictor(models, level, controls):
    model = models[f"a2_{level}"]
    first = True

    def forward(a, b):
        nonlocal first
        masks = {key: F.pixel_unshuffle(predict(models[key], a, b)["logits"], 2).sigmoid() > .5
                 for key in controls}
        raw = model(a, b)
        masks[f"{level}_b0"] = raw["u"].sigmoid() > .5
        masks[f"{level}_b1"] = _ranks(raw["u"]) < lower_median(raw["logq"].exp())
        if first:
            for arm in ("b0", "b1"):
                name = f"{level}_{arm}"
                single = DecisionModel(model, None, arm)(a, b)
                if not torch.equal(single, F.pixel_shuffle(masks[name], 2)[:, 0]):
                    raise ValueError(f"{name} shared and timed masks differ")
            first = False
        return masks

    return forward


def evaluate_paths(models, loader, device):
    """Use each checkpoint's B0 for edits and the same A1/A2-on for retention."""
    metrics, rows = {}, {}
    for level, controls in (("low", SHARED), ("mid", CONTROLS)):
        ref = f"{level}_b0"
        scores, counts = evaluate(loader, _predictor(models, level, controls), device, reference=ref)
        for arm in SHARED:
            if arm in rows and rows[arm] != counts[arm]:
                raise ValueError(f"Source counts changed between low and mid for {arm}")
        readout = scores[f"{level}_b1"]
        for row in [*readout[f"by_k_vs_{ref}"], readout[f"changes_vs_{ref}"]]:
            for direction in ("add", "remove"):
                row[f"net_corrected_{direction}"] = row[f"corrected_{direction}"] - row[f"broken_{direction}"]
        metrics.update(scores)
        rows.update(counts)
    names = (*CONTROLS, "low_b0", "low_b1", "mid_b0", "mid_b1")
    return {k: metrics[k] for k in names}, {k: rows[k] for k in names}


def timing_paths(models, device, benchmark):
    """Interleave five single-view binary outputs, including B1 selection and layout."""
    def baseline(a, b):
        return predict(models["a0"], a, b)["logits"][:, 0].sigmoid() > .5

    def stats(model):
        return {**complexity(model, benchmark["size"]), "passes": 1}

    paths = {"a0": (stats(models["a0"]), baseline)}
    for level in ("low", "mid"):
        for arm in ("b0", "b1"):
            path = DecisionModel(models[f"a2_{level}"], None, arm)
            paths[f"{level}_{arm}"] = (stats(path), path)
    return dict(zip(paths, measure(list(paths.values()), "single", device, **benchmark)))
