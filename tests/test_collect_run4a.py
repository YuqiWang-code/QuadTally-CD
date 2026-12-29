import pytest
from openpyxl import load_workbook

from models.experiment import ROOT, run_path, save_json, training_spec
from tools.collect_metrics import METRICS, collect, update
from tools.run4a_plan import PLAN, read, selection_record


@pytest.fixture
def completed(tmp_path):
    plan = {**read(PLAN), "approved": True}
    seed, = plan["seeds"]
    summaries = {}
    for name in (*plan["first_stage"], "a2_c2d"):
        directory = tmp_path / run_path(plan, name, plan["dataset"], seed)
        config = training_spec(plan, name, plan["dataset"], seed)
        config["code_commit"] = "release"
        scores = dict.fromkeys(METRICS, 0)
        scores.update(tp=3, fp=1, fn=1, f1=.75)
        if name == "a2_c2":
            scores.update(tp=4, fp=0, fn=0, f1=1.)
        summaries[name] = {
            **config, "step": plan["steps"], "best_step": 2750,
            "parameters": 610000, "best_val": scores, "last_val": scores,
        }
        save_json(directory / "config.json", config)
        save_json(directory / "summary.json", summaries[name])
    frozen = ("a2_fixed", "c_fixed", "d_off", "cd_no_c", "cd_no_d", "cd_off",
              "d_no_affinity", "cd_no_affinity", "d_fixed", "cd_fixed", "d_uniform", "cd_uniform")
    report = {
        "plan": plan, "status": "completed", "pairing": {"passed": True}, "split": "val",
        "code_commit": "release", "step": plan["steps"], "training": summaries,
        "selection": selection_record(plan, "release", summaries),
        "metrics": {name: {**scores, "f1": i / 10} for i, name in enumerate(frozen)},
        "frozen_parameters": {name: 600000 + i for i, name in enumerate(frozen)},
    }
    path = tmp_path / plan["version"] / "Run4-A_screen_report.json"
    save_json(path, report)
    return path, report


def test_collects_frozen_rows_by_parent_without_modifying_probe_sheet(tmp_path, completed):
    _, report = completed
    records = list(collect(tmp_path))
    assert len(records) == 26
    assert [r[5] for r in records[:14]] == ["best", "last"] * 7
    parents = ("A2", "A2_C2", "A2_D", "A2_C2D", "A2_C2D", "A2_C2D") + ("A2_D", "A2_C2D") * 3
    for i, (row, arm, parent) in enumerate(zip(records[14:], report["metrics"], parents)):
        assert row[:7] == ("v2_quadtally", f"Run4-A_{parent}_LEVIR_seed36_strict",
                          "LEVIR-CD-256", arm, 36, "frozen", 49500)
        assert row[10] == i / 10 and row[-1] == 600000 + i

    book = load_workbook(ROOT / "docs/experiment_metrics.xlsx")
    probe = book["Run4-A 冻结分支"]
    before = list(probe.values)
    sheet = book["实验指标"]
    update(sheet, records)
    size = sheet.max_row
    update(sheet, records)
    assert sheet.max_row == size and list(probe.values) == before


@pytest.mark.parametrize("reason", ["incomplete", "unpaired"])
def test_missing_screen_keeps_training_records(tmp_path, completed, reason):
    path, report = completed
    if reason == "incomplete":
        report["status"] = "running"
    else:
        report["pairing"]["passed"] = False
    save_json(path, report)
    assert len(list(collect(tmp_path))) == 14


@pytest.mark.parametrize("error", ["combo", "summary", "protocol", "split"])
def test_rejects_stale_or_non_validation_screen(tmp_path, completed, error):
    path, report = completed
    if error == "combo":
        report["selection"]["combo"] = "a2_c3d"
    elif error == "summary":
        report["training"]["a2_d"]["last_val"]["tp"] += 1
    elif error == "protocol":
        report["plan"]["lr"] *= .5
    else:
        report["split"] = "test"
    save_json(path, report)
    with pytest.raises(ValueError, match="Run4-A"):
        list(collect(tmp_path))
