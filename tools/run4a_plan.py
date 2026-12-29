"""Lock one combination after the six full-data Run4-A controls."""

import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from models.experiment import ROOT, run_path, save_json
from tools.summarize import complete_runs

PLAN = ROOT / "docs/experiments/v2_quadtally/Run4-A_plan.json"
CONTEXTS = ["a2_c1", "a2_c2", "a2_c3"]
CONTROLS = ["a0", "a2", *CONTEXTS, "a2_d"]
COMBOS = [c + "d" for c in CONTEXTS]


def frozen_sources(chosen):
    combo = chosen + "d"
    return {
        "a2_fixed": "a2", "c_fixed": chosen, "d_off": "a2_d",
        "cd_no_c": combo, "cd_no_d": combo, "cd_off": combo,
        "d_no_affinity": "a2_d", "cd_no_affinity": combo,
        "d_fixed": "a2_d", "cd_fixed": combo, "d_uniform": "a2_d", "cd_uniform": combo,
    }


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_plan(plan):
    """The selection rule and endpoint are fixed before the first optimizer step."""
    expected = {
        "run": "Run4-A", "version": "v2_quadtally", "dataset": "LEVIR-CD-256",
        "first_stage": CONTROLS, "variants": CONTROLS + COMBOS, "partition": "full",
        "seeds": [36], "paired_init": True, "deterministic": True, "steps": 49500,
        "batch_size": 8, "training_pairs": 7120, "validation_pairs": 1024,
        "warmup": 2475, "lr": .0005, "weight_decay": .0002, "gpu": 0,
        "eval_every": 2750, "save_every": 500, "confirmation_seeds": [36, 42, 73],
        "benchmark": {"warmup": 50, "runs": 300},
        "threshold": .5, "fixed_coefficient": .25, "mixed_weight": .01, "mixed_after": 9900,
        "pretrained": "schanger_small_pretrain.pth",
        "selection": {"metric": "last_val.f1", "tie_order": CONTEXTS, "combos": 1},
        "primary": {"arm": "selected_combo", "reference": "a2", "metric": "last_val.f1", "unit": "pp"},
        "gates": {"min_gain_vs_a2_pp": .10, "max_parameters_exclusive": 5_000_000},
        "bootstrap": {"draws": 10000, "seed": 36, "unit": "source_pair"},
    }
    changed = [key for key, value in expected.items() if plan.get(key) != value]
    if changed:
        raise ValueError(f"Run4-A protocol mismatch: {changed}")


def check_tiles(names, count):
    sources = Counter(name.rsplit("_", 1)[0] for name in names)
    if len(set(names)) != count or len(sources) * 16 != count or set(sources.values()) != {16}:
        raise ValueError(f"Expected {count} unique tiles grouped by LEVIR source")
    return sorted(sources)


def selection_path(plan, outputs):
    return outputs / plan["version"] / "Run4-A_selection.json"


def select_context(training):
    # Rank exact pooled fractions. Identical fractions keep the first preregistered arm.
    def score(arm):
        row = training[arm]["last_val"]
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        return Fraction(2 * tp, 2 * tp + fp + fn)
    return max(CONTEXTS, key=score)


def completed_stage(plan, outputs, revision, arms):
    training = complete_runs(outputs, {**plan, "variants": arms})[plan["seeds"][0]]
    for name, summary in training.items():
        folder = outputs / run_path(plan, name, plan["dataset"], plan["seeds"][0])
        config = read(folder / "config.json")
        if (summary["code_commit"] != revision or config["training_pairs"] != plan["training_pairs"]
                or config["validation_pairs"] != plan["validation_pairs"]
                or Path(config["pretrained"]).name != plan["pretrained"]
                or config["initialization"]["loaded_params"] <= 0):
            raise ValueError(f"{name}: expected the same full-data release and IAILD initialization")
    return training


def selection_record(plan, revision, training):
    chosen = select_context(training)
    return {"code_commit": revision, "rule": plan["selection"], "chosen": chosen,
            "combo": chosen + "d", "seed": plan["seeds"][0], "step": plan["steps"],
            "last_counts": {arm: {k: training[arm]["last_val"][k] for k in ("tp", "fp", "fn")}
                            for arm in CONTEXTS}}


def lock_selection(plan, outputs, revision):
    validate_plan(plan)
    training = completed_stage(plan, outputs, revision, CONTROLS)
    selected = selection_record(plan, revision, training)
    path = selection_path(plan, outputs)
    for arm in COMBOS:
        folder = outputs / run_path(plan, arm, plan["dataset"], selected["seed"])
        if (not path.exists() or arm != selected["combo"]) and any(
                (folder / name).exists() for name in ("config.json", "summary.json")):
            raise ValueError(f"Unexpected combination output: {folder}")
    if path.exists():
        if read(path) != selected:
            raise ValueError("Run4-A selection conflicts with completed controls")
    else:
        save_json(path, selected)
    return selected["combo"]
