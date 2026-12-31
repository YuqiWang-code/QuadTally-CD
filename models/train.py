"""Train one paired RGB model with the step budget specified by a Run plan."""

import argparse
import json
import os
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
from .experiment import check_plan_device, code_commit, plan_seeds, run_path, save_json, training_spec
from .model import TRAIN_VARIANTS, build_model
from .resume import publish_validation, restore_rng, resume_checkpoint, rng_state, save_weights

CKPT_ROOT = Path("/share_datasets/yqwang/checkpoints/QuadTally-CD")
OUTPUT_ROOT = Path("/home/yqwang/outputs/QuadTally-CD")
DEFAULT_PLAN = Path(__file__).resolve().parents[1] / "docs/experiments/v1_quadtally/Run1_plan.json"


def configure_seed(seed, deterministic):
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(args):
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if not plan.get("approved", True):
        raise ValueError(f"{args.plan.name} is not approved for training")
    variant = args.variant
    if variant not in plan["variants"]:
        raise ValueError(f"{variant} is outside {args.plan.name}")
    seeds = plan_seeds(plan)
    seed = seeds[0] if getattr(args, "seed", None) is None else args.seed
    if seed not in seeds:
        raise ValueError(f"Seed {seed} is outside {args.plan.name}")
    dataset = canonical_dataset(args.dataset or plan["dataset"])
    if plan["run"] != "Run0" and dataset != canonical_dataset(plan["dataset"]):
        raise ValueError(f"Dataset {dataset} is outside {args.plan.name}")
    if plan["partition"] == "source80" and dataset != "LEVIR-CD-256":
        raise ValueError("source80 requires LEVIR-CD-256 source identifiers")
    rel = run_path(plan, variant, dataset, seed)
    out, weights = args.output_root / rel, args.checkpoint_root / rel
    spec = training_spec(plan, variant, dataset, seed)
    mixed_weight = spec.get("mixed_weight", 0.1)
    save_every = plan.get("save_every", plan["eval_every"])
    if min(save_every, plan["eval_every"], plan["steps"]) < 1:
        raise ValueError("steps, save_every and eval_every must be positive")
    device = torch.device(args.device)
    check_plan_device(plan, device)
    configure_seed(seed, spec["deterministic"])
    run4 = plan["run"] in ("Run4-A", "Run4-B0")
    snapshots = ()
    if run4:
        if plan["run"] == "Run4-A":
            from tools.run4a_plan import COMBOS, check_tiles, read, selection_path, validate_plan
            validate_plan(plan)
            if variant in COMBOS:
                locked = read(selection_path(plan, args.output_root))
                if locked["combo"] != variant or locked["code_commit"] != code_commit():
                    raise ValueError("Train only the Run4-A combination locked by the first stage")
        else:
            from tools.run4b0_plan import check_tiles, tail_path, tail_steps, validate_plan
            validate_plan(plan)
            if args.workers != plan["workers"]:
                raise ValueError("Run4-B0 requires the paired data loader worker count")
            snapshots = tail_steps(plan)[:-1]
        if args.pretrained.name != plan["pretrained"]:
            raise ValueError(f"{plan['run']} requires the paired SChanger-small IAILD weights")
    model = build_model(variant, args.pretrained, paired_init=spec["paired_init"]).to(device)
    training = ChangeDataset(args.data_root, dataset, "train")
    if plan["partition"] == "source80":
        training.names = levir_partition(training.names)["main"]
    validation = ChangeDataset(args.data_root, dataset, "val", normalization=training.normalization)
    if run4:
        check_tiles(training.names, plan["training_pairs"])
        check_tiles(validation.names, plan["validation_pairs"])
    options = dict(batch_size=plan["batch_size"], num_workers=args.workers, pin_memory=device.type == "cuda")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(training, shuffle=True, generator=generator, drop_last=True, **options)
    val_loader = DataLoader(validation, **options)
    if not len(train_loader):
        raise ValueError("Training subset is smaller than one batch")

    config = {**spec, "save_every": save_every, "code_commit": code_commit(),
              "pretrained": str(args.pretrained), "initialization": model.initialization,
              "normalization": training.normalization, "device": device.type, "workers": args.workers,
              "training_pairs": len(training), "validation_pairs": len(validation)}
    if run4:
        trunk = getattr(model, "backbone", model)
        trunk.recompute_high_res = True
        config["recompute_high_res"] = True
        config["pretrained_scope"] = {
            "source": "IAILD", "layers": "retained single-date SChanger-small layers",
            "encoder_keys": sum(k.startswith(("conv_1.", "encoder")) for k in trunk.state_dict()),
            "encoder_params": sum(p.numel() for k, p in trunk.named_parameters()
                                  if k.startswith(("conv_1.", "encoder"))),
        }
    if plan["run"] == "Run4-B0":
        config["tail_snapshots"] = plan["tail_snapshots"]
    if "gpu" in plan and device.type == "cuda":
        config["physical_gpu"] = plan["gpu"]
    checkpoint = resume_checkpoint(out, weights, config, getattr(args, "resume", "never"))
    stats = complexity(model)
    out.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    save_json(out / "config.json", config)
    save_json(out / "complexity.json", stats)
    print(json.dumps(config), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    step = offset = count = 0
    total_loss = 0.0
    history, best_model = [], None
    epoch_start = generator.get_state()

    def save_last():
        resume = {"optimizer": optimizer.state_dict(), "rng": rng_state(device),
                  "epoch_start": epoch_start, "batch_in_epoch": offset,
                  "loss_sum": total_loss, "loss_count": count,
                  "history": history, "best_model": best_model}
        save_weights(weights / "last.pth", {**config, "step": step, "model": model.state_dict(),
                                            "resume": resume})

    restore = None
    if checkpoint is None:
        if spec["paired_init"]:
            torch.manual_seed(seed)
        save_last()
    else:
        model.load_state_dict(checkpoint["model"])
        state = checkpoint["resume"]
        optimizer.load_state_dict(state["optimizer"])
        step, offset = checkpoint["step"], state["batch_in_epoch"]
        total_loss, count = state["loss_sum"], state["loss_count"]
        history, best_model = state["history"], state["best_model"]
        restore = state["rng"]
        generator.set_state(state["epoch_start"])
        print(f"Resuming {rel} at step {step}", flush=True)
        # A crash may have occurred between publishing last.pth and the validation files.
        summary = publish_validation(out, weights, config, stats, history, best_model, write_best=True)
        if step == plan["steps"]:
            return summary
        del checkpoint, state

    while step < plan["steps"]:
        # Replaying the consumed prefix reconstructs each worker's augmentation RNG.
        # It is the consumed batch count, independent of DataLoader prefetch depth.
        epoch_start = generator.get_state()
        batches = iter(train_loader)
        for _ in range(offset):
            next(batches)
        if restore is not None:
            restore_rng(restore, device)
            restore = None
        for batch in batches:
            step += 1
            offset += 1
            lr = learning_rate(step, plan["steps"], plan["warmup"], plan["lr"])
            weight = mixed_weight if step > spec["mixed_after"] else 0.
            loss = train_batch(model, batch, optimizer, device, lr, weight)
            if (run4 and variant not in ("a0", "a2")
                    and step in (save_every, plan["eval_every"])):
                from .innovations.run4_network import branch_activity
                activity = branch_activity(model, batch, device)
                save_json(out / f"branch_activity_{step}.json", {"step": step, **activity})
            total_loss += loss
            count += 1
            final = step == plan["steps"]
            if step == 1 or step % 100 == 0 or final:
                now = datetime.now().astimezone().isoformat(timespec="seconds")
                print(f"{now} {variant.upper()} step={step}/{plan['steps']} "
                      f"loss={loss:.6f} lr={lr:.8g}", flush=True)
            if step % plan["eval_every"] and not final:
                if step % save_every == 0:
                    save_last()
                continue
            metrics = evaluate(model, val_loader, device, plan["threshold"])
            row = {"step": step, "lr": lr, "loss": total_loss / count, **metrics}
            print(json.dumps(row), flush=True)
            improved = not history or metrics["f1"] > max(record["f1"] for record in history)
            if improved:
                best_model = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}
            history.append(row)
            total_loss, count = 0., 0
            if step in snapshots:
                # Commit the diagnostic weights before advancing the resumable step.
                save_weights(tail_path(weights, step, plan), {**config, "step": step, "model": model.state_dict()})
            save_last()
            summary = publish_validation(out, weights, config, stats, history, best_model, improved)
            if final:
                return summary
            model.train()
        offset = 0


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
    parser.add_argument("--seed", type=int, help="Select a registered seed from this plan")
    parser.add_argument("--resume", choices=("never", "auto"), default="never")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
