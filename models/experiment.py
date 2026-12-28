"""Shared names and code provenance for an experiment."""

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_path(plan, variant, dataset, seed):
    name = f"{plan['run']}_{variant.upper()}_{dataset.split('-')[0]}_seed{seed}_strict"
    return Path(plan["version"]) / name / dataset


def plan_seeds(plan):
    return plan["seeds"] if "seeds" in plan else [plan["seed"]]


def training_spec(plan, variant, dataset, seed):
    fields = ("version", "run", "partition", "batch_size", "steps", "warmup",
              "eval_every", "lr", "weight_decay", "mixed_after", "threshold")
    if "mixed_weight" in plan:
        fields += ("mixed_weight",)
    return {**{k: plan[k] for k in fields}, "dataset": dataset, "variant": variant, "seed": seed,
            "paired_init": plan.get("paired_init", False), "deterministic": plan.get("deterministic", False)}


def check_plan_device(plan, device):
    """Physical GPU IDs refer to nvidia-smi. The selected UUID is CUDA device zero."""
    if "gpu" not in plan or device.type != "cuda":
        return
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(plan["gpu"]), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if device.index not in (None, 0) or not uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError(f"Use the {plan['run']} queue pinned to physical GPU {plan['gpu']}")


def code_commit():
    marker = ROOT / ".commit"
    if marker.is_file():
        return marker.read_text(encoding="utf-8").strip()
    if (ROOT / ".git").exists():
        def git(*args):
            return subprocess.check_output(
                ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT), *args],
                text=True,
            ).strip()

        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--", "models", "tools", "train_scripts",
                    "docs/experiments/*plan.json", "docs/experiments/**/*plan.json")
        return head + ("-dirty" if dirty else "")
    return "unversioned"


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Resolve an experiment directory from its plan")
    parser.add_argument("plan", type=Path)
    parser.add_argument("variant")
    parser.add_argument("dataset", nargs="?")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    seeds = plan_seeds(plan)
    seed = args.seed if args.seed is not None else seeds[0] if len(seeds) == 1 else None
    if seed not in seeds or args.variant not in plan["variants"]:
        parser.error("Select a planned variant and one planned seed")
    print(run_path(plan, args.variant, args.dataset or plan["dataset"], seed).as_posix())
