"""Evaluate a fixed checkpoint and threshold on a single split."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .build import load_model
from .data import ChangeDataset
from .engine import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--dual-view", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model, state = load_model(args.checkpoint, args.device)
    if args.dual_view and not hasattr(model, "dual_view_scores"):
        parser.error("--dual-view requires A2, A5 or A5-17")
    data = ChangeDataset(args.data_root, state["dataset"], args.split, normalization=state["normalization"])
    scores = evaluate(model, DataLoader(data, batch_size=args.batch_size), args.device,
                      args.threshold, args.dual_view)
    report = {"variant": state["variant"], "dataset": data.dataset, "checkpoint": str(args.checkpoint),
              "split": args.split, "threshold": args.threshold, "dual_view": args.dual_view, **scores}
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
