"""Evaluate a fixed checkpoint and threshold on a single split."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .build import load_model
from .data import ChangeDataset
from .engine import evaluate
from .experiment import code_commit


def evaluate_frozen(path, split, device):
    path = path.resolve()
    output = path.with_suffix(f".{split}.json")
    if split == "test" and output.exists():
        raise FileExistsError(f"Test already evaluated: {output}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["manifest"] != str(path) or record["freeze_commit"] != code_commit():
        raise ValueError("Use the original freeze manifest and evaluation revision")
    model, state = load_model(record["checkpoint"], device)
    if state.get("freeze") != record:
        raise ValueError("Manifest differs from the frozen checkpoint")
    data = ChangeDataset(record["data_root"], record["dataset"], split, normalization=record["normalization"])
    if data.names != record["splits"][split]:
        raise ValueError(f"The {split} list differs from the frozen candidate")
    scores = evaluate(model, DataLoader(data, batch_size=record["batch_size"]), device,
                      record["threshold"], record["dual_view"])
    keys = ("manifest", "checkpoint", "training_commit", "freeze_commit", "variant",
            "dataset", "seed", "step", "threshold", "dual_view", "calibration")
    report = {**{k: record[k] for k in keys}, "split": split, "tiles": len(data), **scores}
    with output.open("x" if split == "test" else "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Direct validation only")
    source.add_argument("--freeze", type=Path, help="Frozen candidate JSON for val or one final test")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--dual-view", action="store_true")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze:
        if args.dual_view or any(v is not None for v in (args.threshold, args.data_root, args.output, args.batch_size)):
            parser.error("Frozen evaluations accept only --freeze, --split and --device")
        print(json.dumps(evaluate_frozen(args.freeze, args.split, args.device), indent=2))
        return
    if args.split == "test":
        parser.error("Final test requires --freeze")
    args.threshold = 0.5 if args.threshold is None else args.threshold
    args.data_root = args.data_root or Path("/share_datasets/CD")
    model, state = load_model(args.checkpoint, args.device)
    if args.dual_view and not hasattr(model, "dual_view_scores"):
        parser.error("--dual-view requires A2, A5 or A5-17")
    data = ChangeDataset(args.data_root, state["dataset"], args.split, normalization=state["normalization"])
    scores = evaluate(model, DataLoader(data, batch_size=args.batch_size or 8), args.device,
                      args.threshold, args.dual_view)
    report = {"variant": state["variant"], "dataset": data.dataset, "checkpoint": str(args.checkpoint),
              "split": args.split, "threshold": args.threshold, "dual_view": args.dual_view, **scores}
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
