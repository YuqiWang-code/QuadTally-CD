"""Fit A5-17 on LEVIR-CD training sources and select strength on disjoint sources."""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.build import load_model
from models.data import ChangeDataset, canonical_dataset
from models.data.split import levir_partition
from models.innovations import MarginCalibration, fit_calibration
from models.metrics import ChangeMetrics


STRENGTHS = (0., .01, .02, .04, .06, .08, .1, .125, .15, .2,
             .25, .3, .4, .5, .65, .8, 1., 1.25, 1.5, 2.)


def active_cells(output, target):
    """Keep cells containing a pure-background FP or a TP reachable by the shift."""
    y = F.pixel_unshuffle(target[:, None], 2)
    z = output["z"]
    eligible = y.bool() | (y.sum(1, keepdim=True) == 0)
    keep = (eligible & (z > 0) & (z <= 2)).any(1)
    features = torch.cat((output["h"], output["u"], z, y), dim=1)
    return features.movedim(1, -1)[keep].cpu()


@torch.no_grad()
def select_strength(batches, layer, weights):
    """Score every strength on the same predictions, resolving F1 ties toward zero."""
    metrics = {s: ChangeMetrics() for s in STRENGTHS}
    for output, target in batches:
        for strength, metric in metrics.items():
            layer.install(weights, strength)
            z = layer(output["h"], output["z"])
            metric.update(F.pixel_shuffle(z, 2).squeeze(1) > 0, target)
    scores = {s: metric.compute()["f1"] for s, metric in metrics.items()}
    chosen = max(scores, key=scores.get)
    layer.install(weights, chosen)
    return {"strength": chosen, "dev_f1": scores[chosen], "uncalibrated_dev_f1": scores[0.]}


def calibrate(checkpoint, output, data_root, device, batch_size):
    model, ckpt = load_model(checkpoint, device)
    if (ckpt["variant"] != "a5" or ckpt.get("partition") != "source80"
            or canonical_dataset(ckpt["dataset"]) != "LEVIR-CD-256"):
        raise ValueError("Calibration requires a LEVIR-CD-256 A5 source80 checkpoint")
    if output.resolve() == checkpoint.resolve():
        raise ValueError("Save A5-17 separately from the source A5 checkpoint")

    data = ChangeDataset(data_root, ckpt["dataset"], "train", normalization=ckpt["normalization"])
    data.train = False
    splits = levir_partition(data.names)

    def batches(split):
        data.names = splits[split]
        with torch.no_grad():
            for a, b, y in DataLoader(data, batch_size=batch_size):
                yield model(a.to(device), b.to(device)), y.to(device)

    cells = torch.cat([active_cells(out, y) for out, y in batches("fit")])
    weights = fit_calibration(*cells.split((16, 4, 4, 4), dim=1))
    layer = MarginCalibration().to(device)
    report = select_strength(batches("dev"), layer, weights.to(device))
    report.update(fit_cells=len(cells), fit_images=len(splits["fit"]), dev_images=len(splits["dev"]))
    model.calibration = layer
    output.parent.mkdir(parents=True, exist_ok=True)
    ckpt.pop("resume", None)
    torch.save({**ckpt, "variant": "a5_17", "model": model.state_dict(), "calibration": report}, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    print(json.dumps(calibrate(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
