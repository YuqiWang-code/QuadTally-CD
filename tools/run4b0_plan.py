"""Fixed Run4-A arms and paired training records for the two confirmation seeds."""

from pathlib import Path

from models.experiment import ROOT, run_path
from tools import run4a_plan
from tools.run4a_plan import check_tiles, read
from tools.summarize import complete_runs

PLAN = ROOT / "docs/experiments/v2_quadtally/Run4-B0_plan.json"
ARMS = ["a0", "a2", "a2_c3", "a2_d", "a2_c3d"]
REFERENCE = {"run": "Run4-A", "version": "v2_quadtally", "partition": "full", "seed": 36,
             "code_commit": "f4d82636ff172f1695ce5ffc9b69dc29d295d5e7"}


def validate_plan(plan):
    """Preserve the full-data screen's protocol without repeating context selection."""
    prior = read(run4a_plan.PLAN)
    run4a_plan.validate_plan(prior)
    shared = ("version", "dataset", "partition", "paired_init", "deterministic", "batch_size",
              "steps", "warmup", "eval_every", "save_every", "lr", "weight_decay", "mixed_after",
              "mixed_weight", "threshold", "gpu", "pretrained", "training_pairs", "validation_pairs",
              "fixed_coefficient", "bootstrap", "confirmation_seeds")
    expected = {
        **{k: prior[k] for k in shared},
        "run": "Run4-B0", "variants": ARMS, "seeds": [42, 73], "reference": REFERENCE,
        "workers": 4, "tail_snapshots": 6,
        "calibration": {"seed": 36, "sources": 445, "pairs_per_batch": 5, "bn_layers": 13},
        "primary": {"arms": ["a2_c3", "a2_d"], "references": ["a2", "a0"],
                    "metric": "last_val.f1", "unit": "pp"},
        "gates": {**prior["gates"], "min_paired_wins": 2},
    }
    changed = [k for k, v in expected.items() if plan.get(k) != v]
    if changed:
        raise ValueError(f"Run4-B0 protocol mismatch: {changed}")


def tail_steps(plan):
    """Validation steps to retain for paired BN diagnostics, including last.pth."""
    steps, interval = plan["steps"], plan["eval_every"]
    return [*range(interval, steps, interval), steps][-plan["tail_snapshots"]:]


def tail_path(weights, step, plan):
    return weights / ("last.pth" if step == plan["steps"] else f"val_{step}.pth")


def completed_stage(plan, outputs, revision, arms, seed):
    if seed not in plan["seeds"]:
        raise ValueError(f"Unregistered Run4-B0 seed: {seed}")
    training = complete_runs(outputs, {**plan, "variants": arms, "seeds": [seed]})[seed]
    for arm, summary in training.items():
        folder = outputs / run_path(plan, arm, plan["dataset"], seed)
        cfg = read(folder / "config.json")
        scope = cfg["pretrained_scope"]
        if (summary["code_commit"] != revision or not cfg["recompute_high_res"]
                or any(cfg[k] != plan[k] for k in ("workers", "training_pairs", "validation_pairs",
                                                   "save_every", "tail_snapshots"))
                or (cfg["device"] == "cuda" and cfg["physical_gpu"] != plan["gpu"])
                or Path(cfg["pretrained"]).name != plan["pretrained"]
                or cfg["initialization"]["loaded_params"] != (580849 if arm == "a0" else 566224)
                or scope["source"] != "IAILD" or scope["encoder_params"] != 225018):
            raise ValueError(f"{arm} seed {seed}: expected matched Run4-B0 release, data and IAILD weights")
    return training
