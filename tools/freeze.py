"""Freeze one deployment configuration and its weights before final evaluation."""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.build import load_model
from models.data import ChangeDataset
from models.data.dataset import read_names
from models.data.split import levir_partition
from models.experiment import code_commit
from models.model import predict


@torch.inference_mode()
def select_dev_threshold(model, state, root, device, batch_size, dual_view, recall):
    if state["dataset"] != "LEVIR-CD-256" or state["partition"] != "source80":
        raise ValueError("Dev selection requires LEVIR-CD-256 with source80")
    if not 0 < recall <= 1:
        raise ValueError("Dev recall must be in (0, 1]")
    data = ChangeDataset(root, state["dataset"], "train", normalization=state["normalization"])
    data.train = False
    data.names = levir_partition(data.names)["dev"]
    positives = []
    for a, b, y in DataLoader(data, batch_size=batch_size):
        a, b = a.to(device), b.to(device)
        scores = model.dual_view_scores(a, b) if dual_view else predict(model, a, b)["logits"].sigmoid()
        positives.append(scores[:, 0][y.to(device).bool()].cpu().float())
    scores = torch.cat(positives)
    n = scores.numel()
    if not n:
        raise ValueError("No changed pixels on dev")
    # Include all positives tied at the boundary under the strict > rule.
    cut = scores.kthvalue(n - math.ceil(recall * n) + 1).values
    threshold = torch.nextafter(cut, torch.tensor(-torch.inf)).item()
    return threshold, {"source": "dev", "names": data.names, "target_recall": recall,
                       "achieved_recall": int((scores > threshold).sum()) / n, "positives": n}


def freeze(checkpoint, output, data_root, device="cpu", batch_size=8, dual_view=False,
           threshold=None, dev_recall=None, training_commit=None):
    checkpoint, output, data_root = (p.resolve() for p in (checkpoint, output, data_root))
    mode = "dual" if dual_view else "single"
    snapshot = checkpoint.with_name(f"{checkpoint.stem}.{mode}.frozen.pth")
    if output.suffix != ".json" or output.exists() or snapshot.exists():
        raise ValueError("Choose a new JSON path and an unfrozen checkpoint/view")
    model, state = load_model(checkpoint, device)
    if "freeze" in state:
        raise ValueError("Checkpoint is already frozen")
    if dual_view and not hasattr(model, "dual_view_scores"):
        raise ValueError("Dual-view inference requires A2, A5 or A5-17")
    version = state.get("code_commit") or training_commit
    if not version or (training_commit and training_commit != version):
        raise ValueError("Provide the original --training-commit for checkpoints without a recorded version")
    if dev_recall is not None:
        if threshold is not None:
            raise ValueError("Choose either a fixed threshold or dev recall")
        threshold, selection = select_dev_threshold(
            model, state, data_root, device, batch_size, dual_view, dev_recall)
    else:
        threshold = 0.5 if threshold is None else threshold
        if not math.isfinite(threshold):
            raise ValueError("Threshold must be finite")
        selection = {"source": "fixed"}

    # Lock the split names after choosing the threshold. Test pixels are not needed.
    directory = data_root / state["dataset"]
    fields = ("version", "run", "variant", "dataset", "partition", "normalization", "seed", "step", "steps")
    record = {
        **{k: state[k] for k in fields},
        "manifest": str(output), "checkpoint": str(snapshot), "source_checkpoint": str(checkpoint),
        "training_commit": version, "freeze_commit": code_commit(),
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "calibration": state.get("calibration"), "dual_view": dual_view,
        "threshold": threshold, "decision": "score > threshold", "selection": selection,
        "batch_size": batch_size, "data_root": str(data_root),
        "splits": {s: read_names(directory, s) for s in ("val", "test")},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with snapshot.open("xb") as stream:
        torch.save({"variant": state["variant"], "model": state["model"], "freeze": record}, stream)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dual-view", action="store_true")
    parser.add_argument("--training-commit", help="Training revision for an unversioned Run1 checkpoint")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--threshold", type=float, help="Fixed threshold (default 0.5)")
    mode.add_argument("--dev-recall", type=float, help="Minimum recall on held-out LEVIR training sources")
    record = freeze(**vars(parser.parse_args()))
    print(json.dumps({k: record[k] for k in ("manifest", "checkpoint", "threshold", "dual_view")}, indent=2))


if __name__ == "__main__":
    main()
