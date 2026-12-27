"""Paired RGB patches from the RSML-3 A/B/label/list layout."""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .normalization import NORMALIZATION, train_normalization

DATASETS = ("LEVIR-CD-256", "SYSU-CD-256", "WHU-CD-256", "CDD-CD-256")


def canonical_dataset(name):
    key = name.strip().upper()
    for dataset in DATASETS:
        if key in (dataset, dataset.removesuffix("-256"), dataset.removesuffix("-CD-256")):
            return dataset
    raise ValueError(f"Unknown dataset {name!r}, expected one of {DATASETS}")


def read_names(directory, split):
    path = directory / "list" / f"{split}.txt"
    names = path.read_text(encoding="utf-8").split()
    if not names:
        raise ValueError(f"Empty split: {path}")
    return names


def read_mask(path):
    # CDD has JPEG compression artifacts, even in background patches.
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) >= 128


def _read_rgb(path, mean, std):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy((rgb - mean) / std).permute(2, 0, 1)


class ChangeDataset(Dataset):
    """Return normalized (A, B, mask) tensors, augmenting the training split only."""

    def __init__(self, root, dataset, split, *, normalization=None):
        self.dataset = canonical_dataset(dataset)
        self.directory = Path(root) / self.dataset
        self.names = read_names(self.directory, split)
        self.train = split == "train"
        if normalization is None:
            normalization = NORMALIZATION.get(self.dataset)
        if normalization is None:
            # WHU on RSML-3 uses 5,947 training pairs, unlike SChanger's 4,536.
            normalization = train_normalization(self.directory, read_names(self.directory, "train"))
        self.normalization = normalization
        self.stats = {
            phase: tuple(np.asarray(normalization[phase][key], dtype=np.float32)
                         for key in ("means", "stds"))
            for phase in ("A", "B")
        }

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        a, b = (_read_rgb(self.directory / phase / name, *self.stats[phase])
                for phase in ("A", "B"))
        target = torch.from_numpy(read_mask(self.directory / "label" / name)).float()
        if a.shape != b.shape or a.shape[1:] != target.shape:
            raise ValueError(f"Unaligned A/B/label sizes for {self.dataset}/{name}")
        if self.train:
            flip = random.random() < 0.5
            k = random.randrange(4)
            if flip:
                a, b, target = (x.flip(-1) for x in (a, b, target))
            if k:
                a, b, target = (x.rot90(k, (-2, -1)) for x in (a, b, target))
            if random.random() < 0.5:
                a, b = b, a
        return a.contiguous(), b.contiguous(), target
