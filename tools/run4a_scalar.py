"""Dev-locked constant coefficient control for Di on the same frozen A2-low."""

import os
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.build import load_model
from models.data import ChangeDataset
from models.data.split import levir_partition
from models.experiment import code_commit, save_json
from models.metrics import ChangeMetrics
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools.run4a_edits import edit_counts
from tools.run4a_probe import BATCH, PARENT
from tools.run4a_stats import SourceMetrics


def neighbor_sum(raw):
    """Sum eight probability differences with replicated borders, as in Di."""
    p = raw.sigmoid()
    patches = F.unfold(F.pad(p, (1, 1, 1, 1), mode="replicate"), 3)
    ring = torch.cat((patches[:, :4], patches[:, 5:]), 1).view(p.size(0), 8, *p.shape[-2:])
    return (ring - p).sum(1, keepdim=True)


@torch.no_grad()
def run():
    configure_seed(36, True)
    parent, cfg = load_model(CKPT_ROOT / PARENT, "cuda")
    data = Path("/share_datasets/CD")
    dev = ChangeDataset(data, cfg["dataset"], "train", normalization=cfg["normalization"])
    dev.train = False
    dev.names = levir_partition(dev.names)["dev"]

    def batches(dataset):
        for a, b, y in DataLoader(dataset, batch_size=BATCH, num_workers=2):
            raw = parent.position_features(a.cuda(), b.cuda())[0]
            yield raw, neighbor_sum(raw), y.cuda()

    grid = [0.] + [sign * 2.**i for i in range(-6, 1) for sign in (1, -1)]
    meters = {w: ChangeMetrics() for w in grid}
    for raw, field, y in batches(dev):
        for w in grid:
            meters[w].update((raw + (w * field).tanh()).sigmoid()[:, 0] > .5, y)
    scores = {w: meter.compute()["f1"] for w, meter in meters.items()}
    chosen = max(scores, key=scores.get)
    print("dev", scores, "locked", chosen, flush=True)

    val = ChangeDataset(data, cfg["dataset"], "val", normalization=cfg["normalization"])
    stats, totals = SourceMetrics(), Counter()
    for i, (raw, field, y) in enumerate(batches(val)):
        sources = [name.rsplit("_", 1)[0] for name in val.names[i*BATCH:(i+1)*BATCH]]
        u = F.pixel_unshuffle(raw, 2)
        z = F.pixel_unshuffle(raw + (chosen * field).tanh(), 2)
        stats.update("P", u, y, sources)
        stats.update("fixed", z, y, sources)
        totals.update(edit_counts(u, z, y))
    metrics, contrasts = stats.compute([("fixed", "P")])
    metrics["fixed"].update({k: int(v) for k, v in totals.items()})
    return {
        "scope": "frozen_parent_scalar_control", "code_commit": code_commit(), "parent": PARENT,
        "dev_pairs": len(dev), "val_pairs": len(val), "batch": BATCH, "threshold": .5,
        "dev_f1": scores, "chosen": chosen, "validation": metrics, "contrasts": contrasts,
        "bootstrap": {"seed": 36, "sources": 64, "draws": 10000},
    }


if __name__ == "__main__":
    if os.environ.get("DRY_RUN") == "1":
        print(PARENT, "frozen", "dev -> val", "constant neighbor coefficient")
        raise SystemExit
    torch.set_num_threads(4)
    report = run()
    print(report["validation"]["fixed"], report["contrasts"]["fixed_minus_P"]["f1_pp"])
    save_json(OUTPUT_ROOT / "v2_quadtally/Run4-A_scalar.json", report)
