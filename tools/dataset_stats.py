"""Report paired patch counts and foreground ratios for requested splits."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.data.dataset import DATASETS, canonical_dataset, read_mask, read_names
from models.data.normalization import train_normalization


def scan_split(directory, split):
    names = read_names(directory, split)
    pixels = changed = all_background = 0
    for name in names:
        for phase in ("A", "B"):
            path = directory / phase / name
            if not path.is_file():
                raise FileNotFoundError(path)
        mask = read_mask(directory / "label" / name)
        count = int(mask.sum())
        changed += count
        pixels += mask.size
        all_background += count == 0
    return {
        "count": len(names), "pixels": pixels, "changed": changed,
        "all_background": all_background, "change_ratio_pct": 100 * changed / pixels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val"])
    parser.add_argument("--normalization", action="store_true", help="Compute RGB stats on train only")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    report = {}
    for alias in args.datasets:
        name = canonical_dataset(alias)
        directory = args.root / name
        report[name] = {split: scan_split(directory, split) for split in args.splits}
        if args.normalization:
            report[name]["normalization"] = train_normalization(directory, read_names(directory, "train"))

    output = json.dumps(report, indent=2)
    print(output)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
