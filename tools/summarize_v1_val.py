"""Summarize Run1 at equal update counts and report the best val step separately."""

import argparse
import json
from pathlib import Path

PLAN = Path(__file__).resolve().parents[1] / "docs/experiments/v1_quadtally/Run1_plan.json"


def summarize(outputs):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    rows = {}
    root = outputs / plan["version"]
    for arm in plan["variants"]:
        run = f"{plan['run']}_{arm.upper()}_LEVIR_seed{plan['seed']}_strict"
        path = root / run / plan["dataset"] / "summary.json"
        if not path.exists():
            print(arm, "pending")
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["step"] != plan["steps"]:
            print(arm, row["step"], "of", plan["steps"])
            continue
        rows[arm] = row
        print(f"{arm} last F1={row['last_val']['f1']:.4%} best F1={row['best_val']['f1']:.4%} "
              f"at {row['best_step']}")
    if len(rows) == len(plan["variants"]):
        report = {"dataset": plan["dataset"], "steps": plan["steps"], "arms": rows}
        report["a5_minus_control_pp"] = {
            arm: {key: 100 * (rows["a5"]["last_val"][key] - row["last_val"][key])
                  for key in ("recall", "precision", "oa", "f1", "iou", "kappa", "mixed_f1")}
            for arm, row in rows.items() if arm != "a5"
        }
        (root / "Run1_screen_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    summarize(parser.parse_args().outputs)
