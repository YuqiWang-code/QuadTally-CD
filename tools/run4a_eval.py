"""Run4-A full-training comparisons and within-checkpoint interventions."""

from collections import Counter, defaultdict
from itertools import groupby

import torch
from torch.nn import functional as F
from torch.utils.data import SequentialSampler

from models.complexity import complexity
from models.metrics import ChangeMetrics
from models.model import predict
from tools.benchmark import measure
from tools.run2a_source_pairs import COUNTS
from tools.run4a_edits import edit_counts
from tools.run4a_plan import frozen_sources
from tools.run4a_scalar import neighbor_sum


def trained_paths(chosen):
    return ("a0", "a2", "a2_c1", "a2_c2", "a2_c3", "a2_d", chosen + "d")


def _fixed(raw):
    return raw + (.25 * neighbor_sum(raw)).tanh()


class MaskPath(torch.nn.Module):
    """Run one complete single-view path from RGB, without reusing another arm's logits."""

    def __init__(self, model, name):
        super().__init__()
        self.model = model
        self.name = name

    def forward(self, a, b):
        name = self.name
        if name == "a0":
            raw = predict(self.model, a, b)["logits"]
        else:
            raw = self.model.position_features(
                a, b, use_context=name not in ("cd_no_c", "cd_off"),
                use_detail=name not in ("d_off", "cd_no_d", "cd_off", "d_fixed", "cd_fixed"),
                use_affinity=not name.endswith("_no_affinity"), uniform=name.endswith("_uniform"),
            )[0]
            if name.endswith("_fixed"):
                raw = _fixed(raw)
        return raw[:, 0].sigmoid() > .5


def mask_paths(models, chosen):
    sources = {arm: arm for arm in models}
    sources.update(frozen_sources(chosen))
    return {name: MaskPath(models[parent], name).eval() for name, parent in sources.items()}


def _logits(models, chosen, a, b):
    """The same checkpoint supplies both sides of each branch intervention."""
    raw = {name: predict(model, a, b)["logits"] for name, model in models.items()}
    raw["a2_fixed"] = _fixed(raw["a2"])
    raw["c_fixed"] = _fixed(raw[chosen])
    raw["d_off"] = models["a2_d"].position_features(a, b, use_detail=False)[0]
    cd = models[chosen + "d"]
    raw["cd_no_c"] = cd.position_features(a, b, use_context=False)[0]
    raw["cd_no_d"] = cd.position_features(a, b, use_detail=False)[0]
    raw["cd_off"] = cd.position_features(a, b, use_context=False, use_detail=False)[0]
    raw["d_no_affinity"] = models["a2_d"].position_features(a, b, use_affinity=False)[0]
    raw["cd_no_affinity"] = cd.position_features(a, b, use_affinity=False)[0]
    raw["d_fixed"] = _fixed(raw["d_off"])
    raw["cd_fixed"] = _fixed(raw["cd_no_d"])
    raw["d_uniform"] = models["a2_d"].position_features(a, b, uniform=True)[0]
    raw["cd_uniform"] = cd.position_features(a, b, uniform=True)[0]
    return raw


def _edits(base, score, fixed, target):
    counts = edit_counts(F.pixel_unshuffle(base, 2), F.pixel_unshuffle(score, 2), target)
    before = base[:, 0].sigmoid() > .5
    after = score[:, 0].sigmoid() > .5
    untouched = (fixed[:, 0].sigmoid() > .5) == before
    new = untouched & (before != after)
    counts["fixed_untouched_corrected"] = (new & (after == target.bool())).sum()
    counts["fixed_untouched_broken"] = (new & (after != target.bool())).sum()
    return counts


def _totals(counts):
    result = dict(zip(counts, torch.stack(list(counts.values())).tolist()))
    for prefix in ("", "fixed_untouched_"):
        result[prefix + "net_corrected"] = result[prefix + "corrected"] - result[prefix + "broken"]
    return result


@torch.inference_mode()
def evaluate_paths(models, loader, device, chosen, *, calibrated=None):
    """Pool global scores and return sorted source counts for paired resampling."""
    if not isinstance(loader.sampler, SequentialSampler) or loader.drop_last:
        raise ValueError("Run4-A requires all validation tiles in dataset order")
    paths = mask_paths(models, chosen)
    if calibrated:
        paths.update({arm + "_bn": MaskPath(model, arm).eval() for arm, model in calibrated.items()})
    sources = [name.rsplit("_", 1)[0] for name in loader.dataset.names]
    meters = defaultdict(lambda: defaultdict(ChangeMetrics))
    edits, detail_edits = defaultdict(Counter), defaultdict(Counter)
    off = {"a2_d": "d_off", chosen + "d": "cd_no_d"}
    offset = 0
    for batch in loader:
        a, b, target = (t.to(device) for t in batch)
        raw = _logits(models, chosen, a, b)
        if calibrated:
            raw.update({arm + "_bn": predict(model, a, b)["logits"] for arm, model in calibrated.items()})
        groups = [(source, len(list(group))) for source, group in groupby(sources[offset:offset + len(a)])]
        for name, score in raw.items():
            mask = score[:, 0].sigmoid() > .5
            if offset == 0:
                fast = paths[name](a, b)
                if not torch.equal(fast, mask):
                    raise ValueError(f"{name} training and timed masks differ")
            start = 0
            for source, size in groups:
                span = slice(start, start + size)
                meters[name][source].update(mask[span], target[span])
                start += size
            edits[name].update(_edits(raw["a2"], score, raw["a2_fixed"], target))
        for name, reference in off.items():
            base = raw[reference]
            fixed = raw["d_fixed" if name == "a2_d" else "cd_fixed"]
            detail_edits[name].update(_edits(base, raw[name], fixed, target))
        offset += len(a)

    metrics, rows = {}, {}
    for name, by_source in meters.items():
        total = ChangeMetrics()
        total.counts = torch.stack([m.counts for m in by_source.values()]).sum(0)
        scores = total.compute()
        scores.update(_totals(edits[name]))
        if name in off:
            scores["vs_detail_off"] = {"reference": off[name], **_totals(detail_edits[name])}
        metrics[name] = scores
        values = [by_source[src].compute() for src in sorted(by_source)]
        rows[name] = [[row[k] for k in COUNTS] for row in values]
    return metrics, rows


def timing_paths(models, device, benchmark, chosen):
    """Interleave all nineteen hard-mask paths, including frozen interventions."""
    size = benchmark.get("size", 256)
    paths = {}
    for name, path in mask_paths(models, chosen).items():
        stats = {**complexity(path, size), "passes": 1}
        paths[name] = (stats, path)
    settings = {"size": size, **benchmark}
    return dict(zip(paths, measure(list(paths.values()), "single", torch.device(device), **settings)))
