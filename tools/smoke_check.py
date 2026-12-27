"""Exercise a complete training batch for each Run1 arm without saving weights."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.data import ChangeDataset
from models.data.split import levir_partition
from models.engine import train_batch
from models.model import TRAIN_VARIANTS, build_model
from models.train import CKPT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--pretrained", type=Path, default=CKPT_ROOT / "pretrained/schanger_small_pretrain.pth")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    random.seed(36)
    torch.manual_seed(36)
    data = ChangeDataset(args.data_root, "LEVIR", "train")
    parts = levir_partition(data.names)
    print("Training tiles:", {key: len(value) for key, value in parts.items()})
    data.names = parts["main"]
    batch = next(iter(DataLoader(data, batch_size=2)))
    for variant in TRAIN_VARIANTS:
        model = build_model(variant, args.pretrained).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), weight_decay=2e-4)
        loss = train_batch(model, batch, optimizer, args.device, 5e-4, 0.1)
        print(json.dumps({"variant": variant, **model.initialization, "loss": loss}), flush=True)


if __name__ == "__main__":
    main()
