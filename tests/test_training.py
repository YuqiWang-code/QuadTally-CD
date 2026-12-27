import json
from argparse import Namespace

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from models.build import load_model
from models.data import ChangeDataset
from models.data.split import levir_partition
from models.engine import evaluate
from models.model import build_model
from models.train import DEFAULT_PLAN, train


def test_train_and_calibration_use_disjoint_source_images():
    names = [f"train_{i}_{j}.png" for i in range(1, 446) for j in range(16)]
    parts = levir_partition(names)
    assert [len(p) for p in parts.values()] == [5696, 704, 720]
    assert levir_partition(names[::-1]) == parts
    sources = {key: {n.rsplit("_", 1)[0] for n in group} for key, group in parts.items()}
    assert sum(map(len, sources.values())) == len(set.union(*sources.values())) == 445


def test_train_validate_and_restore(tmp_path):
    torch.set_num_threads(1)
    dataset = "LEVIR-CD-256"
    root = tmp_path / dataset
    for directory in ("A", "B", "label", "list"):
        (root / directory).mkdir(parents=True)
    for split, count in [("train", 10), ("val", 2)]:
        names = [f"{split}_{i}_0.png" for i in range(count)]
        (root / "list" / f"{split}.txt").write_text("\n".join(names))
        for name in names:
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[5:19, 7:23] = 255
            Image.fromarray(mask).save(root / "label" / name)
            for phase, pixels in (("A", mask), ("B", 255 - mask)):
                Image.fromarray(pixels).convert("RGB").save(root / phase / name)

    init = tmp_path / "pretrained.pth"
    state = build_model("a0").state_dict()
    torch.save({"state_dict": {k: v for k, v in state.items() if ".diff." not in k}}, init)
    plan = json.loads(DEFAULT_PLAN.read_text())
    plan.update(steps=3, warmup=1, eval_every=2, mixed_after=1, batch_size=2)
    planfile = tmp_path / "plan.json"
    planfile.write_text(json.dumps(plan))
    args = Namespace(plan=planfile, variant="a5", dataset=None, data_root=tmp_path, workers=0,
                     pretrained=init, output_root=tmp_path / "out", checkpoint_root=tmp_path / "ckpt",
                     device="cpu")
    summary = train(args)
    assert summary["step"] == 3
    assert summary["best_step"] in (2, 3)
    for tag in ("best", "last"):
        model, ckpt = load_model(next(args.checkpoint_root.rglob(tag + ".pth")))
        data = ChangeDataset(tmp_path, dataset, "val", normalization=ckpt["normalization"])
        assert ckpt["training_pairs"] == 8
        assert evaluate(model, DataLoader(data, batch_size=2), "cpu") == summary[tag + "_val"]
