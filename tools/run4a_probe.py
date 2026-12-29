"""Fit isolated C and D heads on held-out training sources of frozen Run3-A."""

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.build import load_model
from models.data import ChangeDataset
from models.data.split import levir_partition
from models.experiment import code_commit, save_json
from models.innovations.run4a import BoundaryDetail, CellContext
from models.losses.change import change_loss
from models.metrics import ChangeMetrics
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools.run4a_audit import capture_pair
from tools.run4a_edits import edit_counts
from tools.run4a_stats import SourceMetrics

CONTEXT = {"C": "match", "C0": "colocated", "Cf": "phase", "Cp": "feedback",
           "Cb": "bounded", "Cs": "compact", "Csb": "compact_bounded"}
DETAIL = {"D": "range_centered", "Du": "centered", "Dr": "range", "Df": "free",
          "Dn": "directional", "Dnc": "directional_centered", "Di": "isotropic"}
STUDIES = {
    "probe": ("C", "C0", "Cf", "Cp", "D", "Du", "Dr", "Df"),
    "geometry": ("C", "Cb", "Cs", "Csb", "Df", "Dn", "Dnc", "Di"),
}
BIASES = (0., -.05, .05, -.1, .1, -.2, .2, -.4, .4, -.8, .8, -1.6, 1.6)
PARENT = "v1_quadtally/Run3-A_A2_LEVIR_seed36_strict/LEVIR-CD-256/last.pth"
EPOCHS = 5
BATCH = 8


def branches(seed, names):
    heads = nn.ModuleDict()
    for modes, cls in ((CONTEXT, CellContext), (DETAIL, BoundaryDetail)):
        for name, mode in modes.items():
            if name not in names:
                continue
            torch.manual_seed(seed)
            heads[name] = cls(mode)
    return heads


def features(dataset, parent, pairs, device):
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, num_workers=2)
    for a, b, y in loader:
        for pair in pairs.values():
            pair.clear()
        with torch.no_grad():
            raw, h, _, e, _ = parent.position_features(a.to(device), b.to(device))
            u = F.pixel_unshuffle(raw, 2)
        yield (u, e, h, *(v for pair in pairs.values() for v in pair), y.to(device))


def corrections(heads, batch):
    u, e, h, a4, b4, a5, b5, _ = batch
    for name, head in heads.items():
        if name in CONTEXT:
            yield name, head((a4, b4), (a5, b5), u.shape[-2:], u)
        else:
            yield name, head(e, h, u)


def fit(parent, heads, batches, seed, device):
    """All heads see identical minibatches. Each has its own loss and optimizer state."""
    cache = [tuple(t.cpu() for t in batch) for batch in batches]
    print("fit features ready", len(cache), flush=True)
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=.0005, weight_decay=.0002)
    history = []
    for epoch in range(EPOCHS):
        losses = Counter()
        order = torch.randperm(len(cache) * BATCH, generator=rng).split(BATCH)
        for ids in order:
            tiles = [(cache[i // BATCH], i % BATCH) for i in ids.tolist()]
            batch = tuple(torch.stack([xs[j][i] for xs, i in tiles]).to(device)
                          for j in range(len(cache[0])))
            u, y = batch[0], batch[-1]
            optimizer.zero_grad(set_to_none=True)
            for name, residual in corrections(heads, batch):
                z, logq = parent.readout(u + residual)
                loss = change_loss({"logits": F.pixel_shuffle(z, 2), "maps": (), "logq": logq},
                                   y, mixed_weight=.01)
                loss.backward()
                losses[name] += loss.detach()
            optimizer.step()
        history.append({key: float(value / len(order)) for key, value in losses.items()})
        print("epoch", epoch + 1, history[-1], flush=True)
    return history


@torch.no_grad()
def select(heads, batches):
    """Choose among the fixed single heads and additive pairs on dev, ties prefer P."""
    meters = defaultdict(ChangeMetrics)
    for batch in batches:
        u, y = batch[0], batch[-1]
        delta = dict(corrections(heads, batch))

        def score(name, z):
            mask = F.pixel_shuffle((z.sigmoid() > .5).float(), 2)[:, 0]
            meters[name].update(mask, y)

        score("P", u)
        for name, shift in delta.items():
            score(name, u + shift)
        for c in (name for name in heads if name in CONTEXT):
            for d in (name for name in heads if name in DETAIL):
                score(c + "+" + d, u + delta[c] + delta[d])
        for bias in BIASES:
            score(bias, u + bias)
    scores = {name: m.compute()["f1"] for name, m in meters.items()}
    bias = max(BIASES, key=scores.get)
    arms = {name: f1 for name, f1 in scores.items() if isinstance(name, str)}
    chosen = max(arms, key=arms.get)
    return {"f1": arms, "chosen": chosen, "bias": bias, "bias_f1": scores[bias]}


@torch.no_grad()
def validate(heads, batches, names, dev):
    """Compare single heads, the prespecified combination and the dev-locked arm."""
    stats, totals = SourceMetrics(), defaultdict(Counter)
    sources = [name.rsplit("_", 1)[0] for name in names]
    if len(set(sources)) != 64 or set(Counter(sources).values()) != {16}:
        raise ValueError("Expected 64 LEVIR validation sources of 16 tiles")
    chosen = dev["chosen"]
    combined = "C+D" if "D" in heads else "Csb+Dn"
    for i, batch in enumerate(batches):
        u, y = batch[0], batch[-1]
        delta = dict(corrections(heads, batch))
        scores = {"P": u, "bias": u + dev["bias"], **{k: u + v for k, v in delta.items()}}
        for arm in (combined, chosen):
            if "+" in arm:
                c, d = arm.split("+")
                scores[arm] = u + delta[c] + delta[d]
        for name, z in scores.items():
            stats.update(name, z, y, sources[i * BATCH:(i + 1) * BATCH])
            totals[name].update(edit_counts(u, z, y))
            totals[name]["abs_sum"] += (z - u).abs().double().sum()
    pairs = [(name, "P") for name in totals if name != "P"]
    pairs += [(name, "bias") for name in heads if name in CONTEXT]
    if "D" in heads:
        pairs += [("C", "C0"), ("Cf", "C"), ("Cp", "C"), ("Du", "D"), ("Dr", "D"),
                  ("Df", "Du"), ("Df", "Dr")]
    else:
        pairs += [("Cb", "C"), ("Cs", "C"), ("Csb", "Cs"), ("Csb", "Cb"),
                  ("Dn", "Df"), ("Dn", "Di"), ("Dn", "Dnc")]
    pairs.extend((combined, single) for single in combined.split("+"))
    if chosen not in ("P", combined):
        pairs += [(chosen, combined), (chosen, "bias")]
    if "+" in chosen:
        pairs.extend((chosen, single) for single in chosen.split("+"))
    metrics, contrasts = stats.compute(dict.fromkeys(pairs))
    for name, values in totals.items():
        m = metrics[name]
        m["mean_abs_shift"] = float(values.pop("abs_sum")) / sum(m[k] for k in ("tp", "fp", "fn", "tn"))
        m.update({k: int(v) for k, v in values.items()})
        assert m["whole_errors"] + m["partial_errors"] + m["mixed_errors"] == m["fp"] + m["fn"]
        assert m["corrected"] - m["broken"] == metrics["P"]["fp"] + metrics["P"]["fn"] - m["fp"] - m["fn"]
        print(name, m["f1"], m["corrected"], m["broken"], flush=True)
    return metrics, contrasts


def run(data, checkpoints, device, seed, study):
    configure_seed(seed, True)
    parent, cfg = load_model(checkpoints / PARENT, device)
    expected = ("Run3-A", "a2", "LEVIR-CD-256", "source80", 36, 49500, .01)
    if tuple(cfg[k] for k in ("run", "variant", "dataset", "partition", "seed", "step", "mixed_weight")) != expected:
        raise ValueError("Expected the source80 A2-low parent")
    parent.requires_grad_(False).eval()
    heads = branches(seed, STUDIES[study]).to(device)
    pairs = capture_pair(parent)
    train = ChangeDataset(data, cfg["dataset"], "train", normalization=cfg["normalization"])
    train.train = False
    parts = levir_partition(train.names)
    sizes = {key: len(names) for key, names in parts.items()}
    if sizes != {"main": 5696, "fit": 704, "dev": 720}:
        raise ValueError("Expected Run3-A training sources")
    train.names = parts["fit"]
    history = fit(parent, heads, features(train, parent, pairs, device), seed, device)
    heads.eval()
    train.names = parts["dev"]
    dev = select(heads, features(train, parent, pairs, device))
    print("locked", dev, flush=True)
    val = ChangeDataset(data, cfg["dataset"], "val", normalization=cfg["normalization"])
    metrics, contrasts = validate(heads, features(val, parent, pairs, device), val.names, dev)
    result = {
        "scope": "frozen_parent_exploratory_validation", "code_commit": code_commit(),
        "parent": PARENT, "parent_commit": cfg["code_commit"], "parent_updates": 0,
        "pretrained": Path(cfg["pretrained"]).name, "device": device, "torch": str(torch.__version__),
        "tiles": {**sizes, "val": len(val)}, "batch": BATCH, "epochs": EPOCHS, "seed": seed,
        "steps_per_head": EPOCHS * sizes["fit"] // BATCH, "lr": .0005, "weight_decay": .0002,
        "mixed_weight": .01, "threshold": .5, "heads": {k: (CONTEXT | DETAIL)[k] for k in heads},
        "fit_loss_by_epoch": history, "dev": dev, "validation": metrics,
        "bootstrap": {"seed": 36, "sources": 64, "draws": 10000}, "contrasts": contrasts,
    }
    if device == "cuda":
        result.update(hardware=torch.cuda.get_device_name(), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--checkpoints", type=Path, default=CKPT_ROOT)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--seed", type=int, default=36)
    parser.add_argument("--study", choices=STUDIES, default="probe")
    args = parser.parse_args()
    if os.environ.get("DRY_RUN") == "1":
        print(PARENT, "frozen", STUDIES[args.study], "fit -> dev -> val",
              EPOCHS, "epochs", "seed", args.seed, "device", args.device)
        raise SystemExit
    torch.set_num_threads(8 if args.device == "cpu" else 4)
    report = run(**vars(args))
    save_json(OUTPUT_ROOT / f"v2_quadtally/Run4-A_{args.study}_seed{args.seed}.json", report)
