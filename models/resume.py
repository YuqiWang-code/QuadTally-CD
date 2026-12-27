"""Atomic training snapshots and validation records derived from them."""

import csv
import random

import numpy as np
import torch

from .experiment import save_json


def training_spec(plan, variant, dataset, seed):
    fields = ("version", "run", "partition", "batch_size", "steps", "warmup",
              "eval_every", "lr", "weight_decay", "mixed_after", "threshold")
    return {**{k: plan[k] for k in fields}, "dataset": dataset, "variant": variant, "seed": seed,
            "paired_init": plan.get("paired_init", False), "deterministic": plan.get("deterministic", False)}


def rng_state(device):
    # Keep the NumPy MT19937 keys in a weights_only-compatible representation.
    kind, keys, pos, cached, value = np.random.get_state()
    return {"python": random.getstate(), "numpy": (kind, keys.tolist(), pos, cached, value),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def save_weights(path, checkpoint):
    tmp = path.with_suffix(".pth.tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def resume_checkpoint(out, weights, config, mode):
    path = weights / "last.pth"
    other = (weights / "best.pth", out / "train_log.csv", out / "summary.json")
    if not path.exists():
        if any(p.exists() for p in other):
            raise FileExistsError(f"Existing results without a training checkpoint: {out}")
        return None
    if mode != "auto":
        raise FileExistsError(f"Existing run: {out}. Use --resume auto to continue.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "resume" not in checkpoint:
        raise ValueError(f"{path} has model weights only; exact resume is unavailable")
    changed = [k for k in config if k != "save_every" and checkpoint.get(k) != config[k]]
    if changed:
        raise ValueError(f"Resume mismatch in {path}: {', '.join(changed)}")
    return checkpoint


def publish_validation(out, weights, config, stats, history, best_model, write_best):
    """Derive the best weights, full CSV and summary from the committed last.pth."""
    if not history:
        return
    best = max(history, key=lambda row: row["f1"])
    if write_best:
        save_weights(weights / "best.pth", {**config, "step": best["step"], "model": best_model})
    tmp = out / "train_log.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(out / "train_log.csv")

    def metrics(row):
        return {k: v for k, v in row.items() if k not in ("step", "lr", "loss")}

    summary = {k: config[k] for k in ("version", "run", "variant", "dataset", "seed", "steps", "code_commit")}
    summary.update(stats, step=history[-1]["step"], best_step=best["step"],
                   best_val=metrics(best), last_val=metrics(history[-1]))
    save_json(out / "summary.json", summary)
    return summary
