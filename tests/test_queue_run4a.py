"""Exercise the single adaptive slot in the Run4-A queue without a GPU."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.experiment import ROOT, run_path, save_json, training_spec
from tools import queue_run, run4a_plan


@pytest.fixture
def staged(tmp_path, monkeypatch):
    source = ROOT / "docs/experiments/v2_quadtally/Run4-A_plan.json"
    plan = json.loads(source.read_text(encoding="utf-8"))
    plan["approved"] = True
    path = tmp_path / "run.json"
    save_json(path, plan)
    outputs = tmp_path / "outputs"
    weights = tmp_path / "weights"
    root = outputs / plan["version"]
    args = ["--plan", str(path), "--output-root", str(outputs), "--checkpoint-root", str(weights)]
    monkeypatch.setattr(queue_run, "code_commit", lambda: "paired")
    monkeypatch.setattr("tools.screen_run4a.reference", lambda p, out: None)
    monkeypatch.setattr(queue_run, "gpu_usage", lambda gpu: dict(
        gpu_uuid=f"card-{gpu}", free_mib=32000, utilization_pct=99, compute_processes=1))
    monkeypatch.setattr(queue_run.time, "sleep", lambda s: pytest.fail("unexpected idle-card wait"))

    def write_run(arm, *, completed=True):
        rel = run_path(plan, arm, plan["dataset"], 36)
        out = outputs / rel
        cfg = {**training_spec(plan, arm, plan["dataset"], 36), "code_commit": "paired"}
        save_json(out / "config.json", cfg)
        (weights / rel).mkdir(parents=True, exist_ok=True)
        (weights / rel / "last.pth").touch()
        if completed:
            (weights / rel / "best.pth").touch()
            (out / "train_log.csv").write_text("step\n49500\n")
            save_json(out / "summary.json", {**cfg, "step": plan["steps"]})

    return plan, args, root, write_run


def test_preview_has_one_deferred_slot_and_no_side_effects(staged, capsys):
    plan, args, root, _ = staged
    save_json(Path(args[1]), {**plan, "approved": False})
    queue_run.main([*args, "--dry-run"])
    preview = capsys.readouterr().out
    assert "approved=False gpu=0 tasks=7" in preview
    assert preview.count("models.train") == 6 and "tools.screen_run4a" in preview
    assert "select exactly one after stage 1: a2_c1d, a2_c2d, a2_c3d" in preview
    with pytest.raises(ValueError, match="not approved"):
        queue_run.main(args)
    with pytest.raises(ValueError, match="physical GPU 0"):
        queue_run.main([*args, "--gpu", "1", "--status"])
    assert not root.parent.exists()


def test_combination_recovery_and_screen_only_restart(staged, monkeypatch, capsys):
    plan, args, root, write_run = staged
    selection = root / "Run4-A_selection.json"
    state = root / "Run4-A_queue_state.json"
    report = root / "Run4-A_screen_report.json"
    events = []

    def select(current, outputs, revision):
        assert current == plan and outputs == root.parent and revision == "paired"
        assert events[:6] == plan["first_stage"]
        if not selection.exists():
            save_json(selection, {"combo": "a2_c2d"})
        events.append("select")
        return json.loads(selection.read_text())["combo"]

    def launch(cmd, *, env, **kwargs):
        assert env["CUDA_VISIBLE_DEVICES"] == "card-0"
        if cmd[2] == "models.train":
            arm = cmd[cmd.index("--variant") + 1]
            assert cmd[cmd.index("--resume") + 1] == "auto"
            events.append(arm)
            if arm == "a2_c2d" and events.count(arm) < 3:
                assert selection.exists()
                write_run(arm, completed=False)
                return SimpleNamespace(returncode=9)
            write_run(arm)
        else:
            assert cmd[2] == "tools.screen_run4a"
            events.append("screen")
            if events.count("screen") == 1:
                return SimpleNamespace(returncode=8)
            save_json(report, {"status": "completed", "code_commit": "paired", "plan": plan,
                               "selection": {"combo": "a2_c2d"}, "pairing": {"passed": True}})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(queue_run.subprocess, "run", launch)
    monkeypatch.setattr(run4a_plan, "lock_selection", select)
    with pytest.raises(RuntimeError, match="exit=9"):
        queue_run.main(args)
    assert events == [*plan["first_stage"], "select", "a2_c2d", "a2_c2d"]
    capsys.readouterr()
    queue_run.main([*args, "--dry-run"])
    preview = capsys.readouterr().out
    assert preview.count("models.train") == 1 and "--variant a2_c2d" in preview
    assert "A2_C2D_LEVIR_seed36_strict resume" in preview
    with pytest.raises(RuntimeError, match="screen exit=8"):
        queue_run.main(args)
    queue_run.main(args)
    queue_run.main(args)
    assert events[9:] == ["select", "a2_c2d", "screen", "select", "screen", "select"]
    saved = json.loads(state.read_text())
    assert saved["status"] == "completed" and saved["combo"] == "a2_c2d"
    assert saved["total"] == len(saved["completed"]) == 7 and saved["skipped"]
    for arm, paired in (("a2_c1d", True), ("a2_c2d", False)):
        save_json(report, {"status": "completed", "code_commit": "paired", "plan": plan,
                           "selection": {"combo": arm}, "pairing": {"passed": paired}})
        with pytest.raises(RuntimeError, match="report-mismatch"):
            queue_run.main(args)


def test_early_failure_and_lock_conflict_block_combination(staged, monkeypatch):
    plan, args, root, write_run = staged
    for arm in plan["first_stage"][:-1]:
        write_run(arm)
    calls = []

    def conflict(*args):
        raise ValueError("changed selection")

    monkeypatch.setattr(run4a_plan, "lock_selection", conflict)
    monkeypatch.setattr(queue_run.Queue, "launch", lambda self, task, cmd: calls.append(task) or 7)
    with pytest.raises(RuntimeError, match="exit=7"):
        queue_run.main(args)
    write_run("a2_d")
    with pytest.raises(ValueError, match="changed selection"):
        queue_run.main(args)
    saved = json.loads((root / "Run4-A_queue_state.json").read_text())
    assert saved["status"] == "failed" and saved["task"] == "selection"
    assert calls == ["Run4-A_A2_D_LEVIR_seed36_strict"] * 2


def test_shared_memory_pressure_requeues_only_cuda_oom(staged, monkeypatch):
    plan, args, root, _ = staged
    samples = iter([6656, 6000, 6656, 7000, 7680])
    pauses, launched = [], []

    def usage(gpu):
        assert gpu == 0
        return dict(gpu_uuid="card-0", free_mib=next(samples), utilization_pct=100, compute_processes=2)

    def launch(cmd, *, stdout, **kwargs):
        launched.append(cmd)
        if len(launched) <= 2:
            print("torch.OutOfMemoryError: CUDA out of memory.", file=stdout)
            return SimpleNamespace(returncode=1)
        raise InterruptedError

    monkeypatch.setattr(queue_run, "gpu_usage", usage)
    monkeypatch.setattr(queue_run.time, "sleep", pauses.append)
    monkeypatch.setattr(queue_run.subprocess, "run", launch)
    with pytest.raises(InterruptedError):
        queue_run.main([*args, "--poll-seconds", "15"])
    assert pauses == [15] * 4 and len(launched) == 3 and launched[0] == launched[1] == launched[2]
    assert "cuda_oom" in (root / "Run4-A_logs/queue.log").read_text()
