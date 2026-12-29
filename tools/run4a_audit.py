"""Read-only Run4-A diagnostics on training data and the frozen A2-low validation split."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.build import load_model
from models.data import ChangeDataset
from models.data.dataset import DATASETS, read_mask, read_names
from models.innovations.run4a import BoundaryDetail, CellContext, paired_evidence
from models.losses.change import change_loss
from models.model import build_model
from models.train import CKPT_ROOT, configure_seed


def training_masks(data):
    for name in DATASETS:
        root = data / name
        names = read_names(root, "train")
        totals = np.zeros(5, dtype=np.int64)
        counts = []
        for filename in names:
            y = read_mask(root / "label" / filename)
            k = y[::2, ::2].astype("uint8") + y[1::2, ::2] + y[::2, 1::2] + y[1::2, 1::2]
            row = np.bincount(k.ravel(), minlength=5)
            counts.append(row[1:4].sum())
            totals += row
        # An illustrative permutation of full batches, not a replay of the training loader.
        batches = np.random.default_rng(36).permutation(counts)[:len(counts)//8*8].reshape(-1, 8).sum(1)
        factor = 1 + 0.05 * 8 * 128**2 / batches[batches > 0]
        rho = totals[1:4].sum() / totals.sum()
        print(name, len(names), totals.tolist(), "positive", totals @ np.arange(5) / (4 * totals.sum()),
              "mixed", rho, "pooled coefficient", 1 + 0.05 / rho, "empty", int((batches == 0).sum()),
              "of", len(batches), "nonempty p10/50/90", np.percentile(factor, [10, 50, 90]))


def pretraining(checkpoints):
    path = checkpoints / "pretrained/schanger_small_pretrain.pth"
    p = build_model("a2", path, paired_init=True)
    source = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    state = p.backbone.state_dict()
    keys = [k for k in state if k.startswith(("encoder", "conv_1."))]
    matched = sum(torch.equal(state[k], source[k]) for k in keys)
    params = sum(t.numel() for k, t in p.backbone.named_parameters() if k in keys)
    print("encoder", matched, "of", len(keys), "parameters", params, "transfer", p.initialization)


def initial_gradients(data, checkpoints):
    """Probe the zero-initialized projections on three batches, without an optimizer."""
    dataset = ChangeDataset(data, "LEVIR-CD-256", "train")
    parent = build_model("a2", checkpoints / "pretrained/schanger_small_pretrain.pth", paired_init=True)
    context, detail = CellContext(), BoundaryDetail()
    pairs = capture_pair(parent)
    torch.manual_seed(36)
    loader = iter(DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0,
                             generator=torch.Generator().manual_seed(36)))
    for _ in range(3):
        for pair in pairs.values():
            pair.clear()
        a, b, y = next(loader)
        with torch.no_grad():
            out = parent(a, b)
        u = out["u"]
        z = u + context(*pairs.values(), u.shape[-2:]) + detail(out["e"], out["h"], u)
        logits, logq = parent.readout(z)
        assert torch.equal(logits, u) and torch.equal(logq, out["logq"])
        loss = change_loss({"logits": F.pixel_shuffle(logits, 2), "maps": out["maps"], "logq": logq},
                           y, mixed_weight=0.)
        gc, gd = torch.autograd.grad(loss, (context.out.weight, detail.out.weight))
        p = F.pixel_shuffle(u.sigmoid(), 2)
        radii = F.max_pool2d(p, 3, 1, 1) + F.max_pool2d(-p, 3, 1, 1)
        print("mean range", float(radii.mean()), "mean abs gradients C D",
              float(gc.abs().mean()), float(gd.abs().mean()))


def capture_pair(model):
    stages = (model.backbone.encoder4[-1], model.backbone.encoder5[-1])
    features = {stage: [] for stage in stages}
    for stage in stages:
        stage.register_forward_hook(lambda layer, inputs, out: features[layer].append(out))
    return features


def count_limits(u, target, totals):
    """Upper envelope for individual sign changes at fixed logits; not jointly attainable."""
    truth = F.pixel_unshuffle(target[:, None], 2).bool()
    prob = u.sigmoid()
    pred = prob > 0.5
    error = pred != truth
    k, q = truth.sum(1, keepdim=True), pred.sum(1, keepdim=True)
    mixed = (k > 0) & (k < 4)
    whole = (k - q).abs() == 4
    p = F.pixel_shuffle(prob, 2)
    radii = F.pixel_unshuffle(F.max_pool2d(p, 3, 1, 1) + F.max_pool2d(-p, 3, 1, 1), 2)
    limit = 0.5 * radii + radii.mean(1, keepdim=True)
    possible = u.abs() < limit
    totals["tp"] += int((pred & truth).sum())
    totals["fp"] += int((pred & ~truth).sum())
    totals["fn"] += int((~pred & truth).sum())
    for tag, region in (("whole", whole), ("partial", ~mixed & ~whole), ("mixed", mixed), ("all", k >= 0)):
        wrong = error & region
        totals[tag] += int(wrong.sum())
        totals[tag + "_soft"] += int((wrong & possible).sum())
        totals[tag + "_unweighted"] += int((wrong & (u.abs() < 1.5)).sum())
        totals[tag + "_costFP"] += int((wrong & pred & possible).sum())
        totals[tag + "_costFN"] += int((wrong & ~pred & possible).sum())
        totals[tag + "_correct_at_risk"] += int((~error & region & possible).sum())
    for width in (4, 8):
        lower = F.max_pool2d(((k == 0) & (q > 0)).float(), width, width)
        raise_ = F.max_pool2d(((k == 4) & (q < 4)).float(), width, width)
        both = F.interpolate(lower * raise_, scale_factor=width, mode="nearest").bool()
        totals[f"both_{2 * width}"] += int((both & error & ~mixed).sum())
    return k, q


def add_histograms(features, k, q, hist):
    regions = {"false_all": (k == 0) & (q == 4), "true_all": (k == 4) & (q == 4),
               "miss_all": (k == 4) & (q == 0), "true_none": (k == 0) & (q == 0)}
    for stage, pair in enumerate(features, 4):
        evidence = paired_evidence(*pair)
        for channel, name in ((-2, "distance"), (-1, "gain")):
            values = F.interpolate(evidence[:, channel, None], size=k.shape[-2:],
                                   mode="bilinear", align_corners=True)
            bins = (values * 1024).long().clamp(0, 2047)
            for label, region in regions.items():
                key = (stage, name, label)
                hist[key] = hist.get(key, 0) + torch.bincount(bins[region], minlength=2048)


@torch.inference_mode()
def frozen_validation(data, checkpoints, device):
    path = checkpoints / "v1_quadtally/Run3-A_A2_LEVIR_seed36_strict/LEVIR-CD-256/last.pth"
    model, cfg = load_model(path, device)
    if (cfg["run"], cfg["step"], cfg["seed"]) != ("Run3-A", 49500, 36):
        raise ValueError("Expected the Run3-A A2-low final checkpoint")
    dataset = ChangeDataset(data, cfg["dataset"], "val", normalization=cfg["normalization"])
    totals, hist = Counter(), {}
    features = capture_pair(model)
    batch_size, workers = (8, 2) if device == "cuda" else (4, 0)
    for batch in DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False):
        for pair in features.values():
            pair.clear()
        a, b, target = (v.to(device) for v in batch)
        k, q = count_limits(model(a, b)["u"], target, totals)
        add_histograms(features.values(), k, q, hist)
    print(device, "batch", batch_size, "tiles", len(dataset), "counts", dict(totals))
    for stage in (4, 5):
        for name in ("distance", "gain"):
            for positive, negative in (("false_all", "true_all"), ("miss_all", "true_none")):
                a, b = [hist[stage, name, label].double() for label in (positive, negative)]
                auc = (a * (b.cumsum(0) - b * 0.5)).sum() / (a.sum() * b.sum())
                print(stage, name, positive, negative, "binned AUC", float(auc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("masks", "pretraining", "gradients", "validation"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="For validation only")
    parser.add_argument("--data", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--checkpoints", type=Path, default=CKPT_ROOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    configure_seed(36, True)
    if args.source == "masks":
        training_masks(args.data)
    elif args.source == "pretraining":
        pretraining(args.checkpoints)
    elif args.source == "gradients":
        initial_gradients(args.data, args.checkpoints)
    else:
        frozen_validation(args.data, args.checkpoints, args.device)
