import pytest

from models.experiment import run_path, save_json
from tools.collect_metrics import METRICS, run4b0_frozen
from tools.run4a_plan import frozen_sources
from tools.run4b0_plan import ARMS, PLAN, read


def test_adds_only_new_diagnostics(tmp_path):
    plan = read(PLAN)
    training, metrics = {}, {}
    for seed in (36, 42, 73):
        phase = {**plan, "run": "Run4-A"} if seed == 36 else plan
        revision = plan["reference"]["code_commit"] if seed == 36 else "confirmation"
        training[seed] = {}
        metrics[seed] = {k: dict.fromkeys(METRICS, 0) for k in
                         [*frozen_sources("a2_c3"), *(arm + "_bn" for arm in ARMS)]}
        for arm in ARMS:
            folder = tmp_path / run_path(phase, arm, plan["dataset"], seed)
            row = {"parameters": 100, "code_commit": revision}
            training[seed][arm] = row
            save_json(folder / "summary.json", row)
    path = tmp_path / plan["version"] / "Run4-B0_screen_report.json"
    report = {"training": training, "metrics": metrics, "plan": plan, "status": "completed",
              "pairing": {"passed": True}, "split": "val", "step": 49500, "code_commit": "confirmation"}
    save_json(path, report)
    rows = list(run4b0_frozen(path, tmp_path))
    assert len(rows) == len({r[:6] for r in rows}) == 39
    assert all(row[3].endswith("_bn") and row[1].startswith("Run4-A_") for row in rows if row[4] == 36)
    report["code_commit"] = "unrelated"
    save_json(path, report)
    with pytest.raises(ValueError, match="summary mismatch"):
        list(run4b0_frozen(path, tmp_path))
