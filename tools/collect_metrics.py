"""Collect completed validation summaries into docs/experiment_metrics.xlsx."""

import argparse
import json
import sys
from copy import copy
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from models.experiment import run_path, training_spec
from tools.run4a_plan import frozen_sources, selection_record, validate_plan

METRICS = (
    "recall", "precision", "oa", "f1", "iou", "kappa", "mixed_f1",
    "pure_bg_fp", "pure_change_fn", "mixed_fp", "mixed_tp", "mixed_fn",
)


def run4a_frozen(path, completed):
    """Associate each intervention with the checkpoint from which it was evaluated."""
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["status"] != "completed" or not report["pairing"]["passed"]:
        return
    plan = report["plan"]
    validate_plan(plan)
    dataset = plan["dataset"]
    seed, = plan["seeds"]
    selection = report["selection"]
    chosen, combo = selection["chosen"], selection["combo"]
    revision = report["code_commit"]
    if (not plan["approved"] or plan["version"] != path.parent.name or report["split"] != "val"
            or report["step"] != plan["steps"] or combo not in plan["variants"]
            or set(completed) != {*plan["first_stage"], combo}
            or set(report["training"]) != set(completed)
            or selection != selection_record(plan, revision, report["training"])):
        raise ValueError(f"Run4-A frozen comparison mismatch in {path}")
    for arm, (config, summary) in completed.items():
        expected = training_spec(plan, arm, dataset, seed)
        if (report["training"].get(arm) != summary or summary["code_commit"] != revision
                or any(config.get(k) != v for k, v in expected.items())):
            raise ValueError(f"Run4-A training mismatch for {arm} in {path}")
    for arm, parent in frozen_sources(chosen).items():
        scores = report["metrics"][arm]
        run = run_path(plan, parent, dataset, seed).parent.name
        yield (
            plan["version"], run, dataset, arm, seed, "frozen", report["step"],
            *(scores[key] for key in METRICS), report["frozen_parameters"][arm],
        )


def run4b0_frozen(path, outputs):
    """Keep seed 36 on its original training rows. Only its five BN paths are new."""
    from tools import run4b0_plan

    report = run4b0_plan.read(path)
    if report["status"] != "completed" or not report["pairing"]["passed"]:
        return
    plan = report["plan"]
    run4b0_plan.validate_plan(plan)
    if (report["step"] != plan["steps"] or report["split"] != "val"
            or plan["version"] != path.parent.name):
        raise ValueError(f"Run4-B0 comparison mismatch in {path}")
    for seed in plan["confirmation_seeds"]:
        original = seed == plan["reference"]["seed"]
        phase = {**plan, "run": plan["reference"]["run"]} if original else plan
        revision = plan["reference"]["code_commit"] if original else report["code_commit"]
        training = report["training"][str(seed)]
        parents = {arm + "_bn": arm for arm in plan["variants"]}
        if not original:
            parents.update(frozen_sources("a2_c3"))
        for parent in plan["variants"]:
            folder = outputs / run_path(phase, parent, plan["dataset"], seed)
            if (training[parent]["code_commit"] != revision
                    or training[parent] != run4b0_plan.read(folder / "summary.json")):
                raise ValueError(f"Run4-B0 summary mismatch: {parent} seed {seed}")
        for name, parent in parents.items():
            scores = report["metrics"][str(seed)][name]
            run = run_path(phase, parent, plan["dataset"], seed).parent.name
            yield (plan["version"], run, plan["dataset"], name, seed, "frozen", report["step"],
                   *(scores[key] for key in METRICS), training[parent]["parameters"])


def collect(outputs):
    run4a = {}
    for path in sorted(outputs.glob("*/*/*/summary.json")):
        version, run, dataset, _ = path.relative_to(outputs).parts
        summary = json.loads(path.read_text(encoding="utf-8"))
        config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
        budget = config["steps"]
        if (config["version"] != version or config["dataset"] != dataset
                or any(config[key] != summary[key] for key in ("dataset", "variant", "seed"))
                or any(summary[key] != config[key] for key in ("version", "run", "steps", "code_commit")
                       if key in summary)):
            raise ValueError(f"Experiment mismatch in {path}")
        if summary["step"] != budget:
            print(f"跳过 {version}/{run}/{dataset}（{summary['step']:,}/{budget:,} 步）")
            continue
        if config.get("run") == "Run4-A":
            run4a[summary["variant"]] = config, summary
        for tag, step in (("best", summary["best_step"]), ("last", summary["step"])):
            scores = summary[f"{tag}_val"]
            yield (
                version, run, dataset, summary["variant"], summary["seed"], tag, step,
                *(scores[key] for key in METRICS), summary["parameters"],
            )

    for path in sorted(outputs.glob("*/Run3-[BC]_screen_report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        plan = report["plan"]
        if report["status"] != "completed" or not report["pairing"]["passed"]:
            continue
        version = path.parent.name
        run = plan["run"]
        if (plan["version"] != version or path.name != f"{run}_screen_report.json" or report["split"] != "val"
                or report["step"] != plan["steps"] or (run == "Run3-B" and plan["backbone_updates"] != 0)):
            raise ValueError(f"Frozen comparison mismatch in {path}")
        seed, = plan["seeds"]
        # A2-mid's last row already records B0. Only B1 is an additional frozen path.
        paths = plan["paths"] if run == "Run3-B" else ["mid_b1"]
        for arm in paths:
            scores = report["metrics"][arm]
            yield (
                version, f"{run}_A2_LEVIR_seed{seed}_strict", plan["dataset"], arm, seed,
                "frozen", report["step"], *(scores[key] for key in METRICS), report["timing"][arm]["parameters"],
            )
    for path in sorted(outputs.glob("*/Run4-A_screen_report.json")):
        yield from run4a_frozen(path, run4a)
    for path in sorted(outputs.glob("*/Run4-B0_screen_report.json")):
        yield from run4b0_frozen(path, outputs)


def update(sheet, records):
    # Version, run, dataset, variant, seed and checkpoint identify a row.
    positions = {row[:6]: i for i, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), 2)
                 if row[0] is not None}
    next_row = max(positions.values(), default=1) + 1
    for row in records:
        key = row[:6]
        if key not in positions:
            positions[key] = next_row
            next_row += 1
        index = positions[key]
        for col, value in enumerate(row, 1):
            cell = sheet.cell(index, col, value)
            if index != 2:
                source = sheet.cell(2, col)
                cell.number_format = source.number_format
                cell.font = copy(source.font)
                cell.alignment = copy(source.alignment)
        sheet.row_dimensions[index].height = sheet.row_dimensions[2].height

    table = sheet.tables["ValidationMetrics"]
    table.ref = table.autoFilter.ref = f"A1:T{sheet.max_row}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--xlsx", type=Path, default=ROOT / "docs" / "experiment_metrics.xlsx")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    records = list(collect(args.outputs))
    for row in records:
        print(*row[:7], f"F1={row[10]:.4%}")
    print(f"完整验证记录 {len(records)} 行")
    if args.dry_run or not records:
        return
    workbook = load_workbook(args.xlsx)
    update(workbook["实验指标"], records)
    workbook.save(args.xlsx)


if __name__ == "__main__":
    main()
