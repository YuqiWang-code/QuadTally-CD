"""Train one paired RGB model with the step budget specified by a Run plan."""

import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .complexity import complexity
from .data import ChangeDataset, canonical_dataset
from .data.split import levir_partition
from .engine import evaluate, learning_rate, train_batch
from .model import TRAIN_VARIANTS, build_model

CKPT_ROOT = Path("/share_datasets/yqwang/checkpoints/QuadTally-CD")
OUTPUT_ROOT = Path("/home/yqwang/outputs/QuadTally-CD")
DEFAULT_PLAN = Path(__file__).resolve().parents[1] / "docs/experiments/v1_quadtally/Run1_plan.json"


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def train(args):
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    variant = args.variant
    if variant not in plan["variants"]:
        raise ValueError(f"{variant} is outside {args.plan.name}")
    seed = plan["seed"]
    dataset = canonical_dataset(args.dataset or plan["dataset"])
    if plan["partition"] == "source80" and dataset != "LEVIR-CD-256":
        raise ValueError("source80 requires LEVIR-CD-256 source identifiers")
    run = f"{plan['run']}_{variant.upper()}_{dataset.split('-')[0]}_seed{seed}_strict"
    rel = Path(plan["version"]) / run / dataset
    out, weights = args.output_root / rel, args.checkpoint_root / rel
    if (out / "train_log.csv").exists() or (weights / "best.pth").exists():
        raise FileExistsError(f"Existing run: {rel}. Use distinct output and checkpoint roots.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device)
    model = build_model(variant, args.pretrained).to(device)
    training = ChangeDataset(args.data_root, dataset, "train")
    if plan["partition"] == "source80":
        training.names = levir_partition(training.names)["main"]
    validation = ChangeDataset(args.data_root, dataset, "val", normalization=training.normalization)
    options = dict(batch_size=plan["batch_size"], num_workers=args.workers, pin_memory=device.type == "cuda")
    # The paired arms consume the same image order, independent of head initialization.
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(training, shuffle=True, generator=generator, drop_last=True, **options)
    val_loader = DataLoader(validation, **options)
    if not len(train_loader):
        raise ValueError("Training subset is smaller than one batch")
    stats = complexity(model)
    config = {**plan, "variant": variant, "dataset": dataset, "pretrained": str(args.pretrained),
              "initialization": model.initialization, "normalization": training.normalization,
              "training_pairs": len(training), "validation_pairs": len(validation)}
    out.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    save_json(out / "config.json", config)
    save_json(out / "complexity.json", stats)
    print(json.dumps(config), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    step, best, best_step = 0, None, None
    total_loss, count = 0.0, 0
    with (out / "train_log.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        while step < plan["steps"]:
            for batch in train_loader:
                step += 1
                lr = learning_rate(step, plan["steps"], plan["warmup"], plan["lr"])
                loss = train_batch(model, batch, optimizer, device, lr, 0.1 if step > plan["mixed_after"] else 0.)
                total_loss += loss
                count += 1
                final = step == plan["steps"]
                if step == 1 or step % 100 == 0 or final:
                    now = datetime.now().astimezone().isoformat(timespec="seconds")
                    print(f"{now} {variant.upper()} step={step}/{plan['steps']} "
                          f"loss={loss:.6f} lr={lr:.8g}", flush=True)
                if step % plan["eval_every"] and not final:
                    continue
                metrics = evaluate(model, val_loader, device, plan["threshold"])
                row = {"step": step, "lr": lr, "loss": total_loss / count, **metrics}
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(json.dumps(row), flush=True)
                total_loss, count = 0., 0
                checkpoint = {**config, "step": step, "model": model.state_dict()}
                if best is None or metrics["f1"] > best["f1"]:
                    best, best_step = metrics, step
                    torch.save(checkpoint, weights / "best.pth")
                torch.save(checkpoint, weights / "last.pth")
                summary = {"variant": variant, "dataset": dataset, "seed": seed, "step": step,
                           "best_step": best_step, "best_val": best, "last_val": metrics, **stats}
                save_json(out / "summary.json", summary)
                if final:
                    return summary
                model.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--variant", choices=TRAIN_VARIANTS, required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=CKPT_ROOT)
    parser.add_argument("--pretrained", type=Path, default=CKPT_ROOT / "pretrained/schanger_small_pretrain.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
