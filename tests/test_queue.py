import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from models.experiment import ROOT, run_path, save_json, training_spec
from tools import queue_run


@pytest.fixture
def queue(tmp_path, monkeypatch):
    path = ROOT / "docs/experiments/v1_quadtally/Run2_plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    plan.update(run="Trial", approved=True, variants=["a2", "a5"], seeds=[36, 42], steps=10)
    planfile = tmp_path / "trial.json"
    save_json(planfile, plan)
    args = ["--plan", str(planfile), "--output-root", str(tmp_path / "out"),
            "--checkpoint-root", str(tmp_path / "weights"), "--gpu", "1"]
    monkeypatch.setattr(queue_run, "code_commit", lambda: "local")
    monkeypatch.setattr(queue_run, "free_memory", lambda gpu: 32000)
    return plan, args


def store(tmp_path, plan, arm, seed, step):
    rel = run_path(plan, arm, plan["dataset"], seed)
    out = tmp_path / "out" / rel
    config = {**training_spec(plan, arm, plan["dataset"], seed), "code_commit": "local"}
    save_json(out / "config.json", config)
    save_json(out / "summary.json", {**config, "step": step})
    (out / "train_log.csv").write_text("step\n" + str(step))
    weights = tmp_path / "weights" / rel
    weights.mkdir(parents=True, exist_ok=True)
    for tag in ("best", "last"):
        (weights / f"{tag}.pth").write_bytes(b"checkpoint")
    return weights


def test_status_and_dry_run_preview_unapproved_queue_without_writes(tmp_path, queue, capsys):
    plan, args = queue
    save_json(Path(args[1]), {**plan, "approved": False})
    queue_run.main([*args, "--status"])
    status = capsys.readouterr().out
    assert "approved=False" in status and "tasks=4" in status
    assert "models.train" not in status
    queue_run.main([*args, "--dry-run"])
    commands = capsys.readouterr().out
    assert commands.count("--resume auto") == 4
    assert "tools.summarize" in commands
    with pytest.raises(ValueError, match="not approved"):
        queue_run.main(args)
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "weights").exists()


def test_queue_recovers_in_seed_order_waits_retries_then_summarizes(tmp_path, queue, monkeypatch):
    plan, args = queue
    root = tmp_path / "out" / plan["version"]
    store(tmp_path, plan, "a2", 36, 10)
    store(tmp_path, plan, "a5", 36, 5)
    save_json(root / "Trial_queue_state.json", {"status": "running", "task": "stale"})
    calls, sleeps = [], []
    samples = iter([100, 32000, 32000, 32000, 32000])
    monkeypatch.setattr(queue_run, "free_memory", lambda gpu: next(samples))
    monkeypatch.setattr(queue_run.time, "sleep", sleeps.append)

    def launch(cmd, *, env, **kwargs):
        assert env["CUDA_VISIBLE_DEVICES"] == "1"
        if "tools.summarize" in cmd:
            calls.append("summary")
            return SimpleNamespace(returncode=0)
        assert cmd[cmd.index("--resume") + 1] == "auto"
        arm, seed = cmd[cmd.index("--variant") + 1], int(cmd[cmd.index("--seed") + 1])
        calls.append((arm, seed))
        if len(calls) == 1:
            return SimpleNamespace(returncode=1)
        store(tmp_path, plan, arm, seed, 10)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(queue_run.subprocess, "run", launch)
    queue_run.main(args)
    assert calls == [("a5", 36), ("a5", 36), ("a2", 42), ("a5", 42), "summary"]
    assert sleeps == [60]
    state = json.loads((root / "Trial_queue_state.json").read_text())
    assert state["status"] == "completed" and len(state["completed"]) == 4
    log = (root / "Trial_logs/queue.log").read_text()
    assert "waiting" in log and "retrying" in log and "resume" in log


def test_exhausted_retries_stop_before_next_task(tmp_path, queue, monkeypatch):
    plan, args = queue
    failed = []
    monkeypatch.setattr(queue_run.Queue, "launch", lambda self, task, cmd: failed.append(task) or 9)
    with pytest.raises(RuntimeError, match="exit=9"):
        queue_run.main(args)
    assert failed == ["Trial_A2_LEVIR_seed36_strict"] * 2
    state = tmp_path / "out" / plan["version"] / "Trial_queue_state.json"
    assert json.loads(state.read_text())["status"] == "failed"


def test_missing_checkpoint_or_changed_plan_cannot_be_skipped(tmp_path, queue, monkeypatch):
    plan, args = queue
    monkeypatch.setattr(queue_run.Queue, "launch", lambda *args: pytest.fail("unexpected training"))
    weights = store(tmp_path, plan, "a2", 36, 10)
    (weights / "last.pth").unlink()
    with pytest.raises(RuntimeError, match="missing-last"):
        queue_run.main(args)
    store(tmp_path, plan, "a2", 36, 10)
    save_json(Path(args[1]), {**plan, "lr": 1e-5})
    with pytest.raises(RuntimeError, match="config-mismatch"):
        queue_run.main(args)


def test_second_queue_cannot_start_during_same_run(tmp_path):
    path = tmp_path / "queue.lock"
    with path.open("a+b") as first, path.open("a+b") as second:
        queue_run.lock_queue(first)
        with pytest.raises(RuntimeError, match="already active"):
            queue_run.lock_queue(second)
    with path.open("a+b") as fresh:
        queue_run.lock_queue(fresh)


def test_distinct_budgets_require_distinct_run_directories(tmp_path, queue, capsys):
    plan, args = queue
    second = tmp_path / "long.json"
    save_json(second, {**plan, "steps": 50, "run": "TrialLong"})
    queue_run.main([*args, "--plan", str(second), "--dry-run"])
    assert capsys.readouterr().out.count("--resume auto") == 8
    with pytest.raises(SystemExit):
        queue_run.main([*args, "--plan", args[1], "--dry-run"])


@pytest.fixture
def screening(queue):
    _, args = queue
    plan = json.loads((ROOT / "docs/experiments/v1_quadtally/Run2-A_plan.json").read_text(encoding="utf-8"))
    plan["steps"] = 10
    save_json(Path(args[1]), plan)
    return plan, args[:-2]


def test_run2a_is_pinned_even_in_preview(tmp_path, screening, capsys):
    plan, args = screening
    queue_run.main([*args, "--dry-run"])
    preview = capsys.readouterr().out
    assert "gpu=1 tasks=4" in preview
    assert preview.count("models.train") == 4
    assert "tools.screen_run2a" in preview and "tools.summarize" not in preview
    with pytest.raises(ValueError, match="physical GPU 1"):
        queue_run.main([*args, "--gpu", "0", "--dry-run"])
    save_json(Path(args[1]), {**plan, "gpu": 0})
    with pytest.raises(ValueError, match="physical GPU 1"):
        queue_run.main([*args, "--gpu", "1"])
    assert not (tmp_path / "out").exists()


def test_run2a_shares_gpu_for_training_waits_only_for_screen_and_resumes(tmp_path, screening, monkeypatch):
    plan, args = screening
    for arm in plan["variants"][:-1]:
        store(tmp_path, plan, arm, 36, plan["steps"])
    root = tmp_path / "out" / plan["version"]
    report = root / "Run2-A_screen_report.json"
    status = root / "Run2-A_queue_state.json"
    idle = (30000, 0, "")
    readings = iter([(21000, 80, "789\n"), idle, (30000, 0, "789\n"), idle, (30000, 60, ""),
                     (1200, 0, ""), idle, idle, idle, idle])
    calls, sleeps = [], []

    def smi(cmd, **kwargs):
        nonlocal jobs
        assert cmd[:3] == ["nvidia-smi", "-i", "1"]
        if "--query-compute-apps=pid" in cmd:
            return jobs
        free, util, jobs = next(readings)
        return f"GPU-card-one, {free}, {util}\n"

    def launch(cmd, *, env, **kwargs):
        assert env["CUDA_VISIBLE_DEVICES"] == "GPU-card-one"
        assert cmd[cmd.index("--device") + 1] == "cuda"
        calls.append(cmd[2])
        if cmd[2] == "models.train":
            assert not sleeps
            state = json.loads(status.read_text())
            assert state["compute_processes"] == 1 and state["utilization_pct"] == 80
            assert state["free_mib"] == 21000 and state["status"] == "running"
            assert cmd[cmd.index("--variant") + 1] == "a5"
            store(tmp_path, plan, "a5", 36, plan["steps"])
            return SimpleNamespace(returncode=0)
        assert cmd[2] == "tools.screen_run2a"
        assert cmd[cmd.index("--checkpoints") + 1] == str(tmp_path / "weights")
        if calls.count("tools.screen_run2a") == 1:
            return SimpleNamespace(returncode=8)
        save_json(report, {"status": "completed", "plan": plan, "code_commit": "local"})
        return SimpleNamespace(returncode=0)

    jobs = ""
    monkeypatch.setattr(queue_run.subprocess, "check_output", smi)
    monkeypatch.setattr(queue_run.subprocess, "run", launch)
    monkeypatch.setattr(queue_run.time, "sleep", sleeps.append)
    with pytest.raises(RuntimeError, match="screen exit=8"):
        queue_run.main(args)
    assert json.loads(status.read_text())["status"] == "failed"
    assert sleeps == [60] * 6
    queue_run.main(args)
    queue_run.main(args)
    result = json.loads(status.read_text())
    assert result["status"] == "completed" and result["skipped"] and result["gpu"] == 1
    assert calls == ["models.train", "tools.screen_run2a", "tools.screen_run2a"]
    assert sleeps == [60] * 7
    save_json(report, {"status": "completed", "plan": plan, "code_commit": "other"})
    with pytest.raises(RuntimeError, match="report-mismatch"):
        queue_run.main(args)


@pytest.fixture
def ablation(queue):
    _, args = queue
    plan = json.loads((ROOT / "docs/experiments/v1_quadtally/Run2-B_plan.json").read_text(encoding="utf-8"))
    save_json(Path(args[1]), plan)
    return plan, args[:-2]


def test_run2b_preview_pins_gpu_zero_and_orders_off_arms(tmp_path, ablation, capsys):
    plan, args = ablation
    assert plan["approved"] and plan["steps"] == plan["mixed_after"] == 49500
    assert plan["train_min_free_mib"] == 16384
    queue_run.main([*args, "--dry-run"])
    preview = capsys.readouterr().out
    assert "gpu=0 tasks=2" in preview
    assert preview.index("--variant a2") < preview.index("--variant a5") < preview.index("tools.screen_run2b")
    assert preview.count("--resume auto") == 2
    with pytest.raises(ValueError, match="physical GPU 0"):
        queue_run.main([*args, "--gpu", "1", "--status"])
    save_json(Path(args[1]), {**plan, "gpu": 1})
    with pytest.raises(ValueError, match="physical GPU 0"):
        queue_run.main([*args, "--gpu", "0"])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("run", ["Run2-B", "Run3-A"])
def test_ablation_checks_reference_and_resumes_own_screen(tmp_path, queue, monkeypatch, run):
    _, args = queue
    args = args[:-2]
    plan = json.loads((ROOT / f"docs/experiments/v1_quadtally/{run}_plan.json").read_text(encoding="utf-8"))
    save_json(Path(args[1]), plan)
    module = "tools.screen_run2b" if run == "Run2-B" else "tools.screen_run3a"
    root = tmp_path / "out" / plan["version"]
    status = root / f"{run}_queue_state.json"
    report = root / f"{run}_screen_report.json"
    events = []
    blocked = True

    def reference(current, outputs, checkpoints):
        assert current == plan and outputs == tmp_path / "out" and checkpoints == tmp_path / "weights"
        assert (root / f"{run}_logs/queue.lock").is_file()
        events.append("reference")
        if blocked:
            raise ValueError("missing Run2-A")

    # Busy during both training launches, then two consecutive idle samples for measurement.
    samples = iter([(16383, 0), (16384, 1), (17000, 1), (32000, 1), (32000, 0), (32000, 0)])

    def usage(gpu):
        assert gpu == 0
        free, jobs = next(samples)
        return dict(gpu_uuid="GPU-card-zero", free_mib=free, compute_processes=jobs,
                    utilization_pct=99 if jobs else 0)

    def launch(cmd, *, env, **kwargs):
        assert env["CUDA_VISIBLE_DEVICES"] == "GPU-card-zero"
        if cmd[2] == "models.train":
            arm = cmd[cmd.index("--variant") + 1]
            events.append(arm)
            store(tmp_path, plan, arm, 36, plan["steps"])
        else:
            assert cmd[2] == module
            events.append("screen")
            save_json(report, {"status": "completed", "plan": plan, "code_commit": "local"})
        return SimpleNamespace(returncode=0)

    monkeypatch.setitem(sys.modules, module, SimpleNamespace(check_reference=reference))
    monkeypatch.setattr(queue_run, "gpu_usage", usage)
    monkeypatch.setattr(queue_run.subprocess, "run", launch)
    monkeypatch.setattr(queue_run.time, "sleep", events.append)
    with pytest.raises(ValueError, match="missing Run2-A"):
        queue_run.main(args)
    assert json.loads(status.read_text())["status"] == "failed"
    blocked = False
    save_json(root / "Run2-A_screen_report.json", {"status": "completed", "code_commit": "other"})
    queue_run.main(args)
    assert events == ["reference", "reference", 60, "a2", "a5", 60, 60, "screen"]
    queue_run.main(args)
    state = json.loads(status.read_text())
    assert state["status"] == "completed" and state["skipped"] and state["gpu"] == 0
    assert len(state["completed"]) == 2 and events[-1] == "reference"
    save_json(report, {"status": "completed", "plan": plan, "code_commit": "other"})
    with pytest.raises(RuntimeError, match="report-mismatch"):
        queue_run.main(args)


def test_run3a_screen_only_on_card_one(tmp_path, queue, monkeypatch, capsys):
    _, args = queue
    plan = json.loads((ROOT / "docs/experiments/v1_quadtally/Run3-A_plan.json").read_text())
    save_json(Path(args[1]), plan)
    monkeypatch.setattr(queue_run, "code_commit", lambda: "screen-rev")
    with pytest.raises(ValueError, match="physical GPU 0"):
        queue_run.main([*args, "--dry-run"])
    args += ["--screen-from", "local"]
    root = tmp_path / "out" / plan["version"]
    monkeypatch.setitem(sys.modules, "tools.screen_run3a", SimpleNamespace(check_reference=lambda *args: None))
    store(tmp_path, plan, "a2", 36, plan["steps"])
    with pytest.raises(RuntimeError, match="pending"):
        queue_run.main(args)
    store(tmp_path, plan, "a5", 36, plan["steps"])
    queue_run.main([*args, "--dry-run"])
    preview = capsys.readouterr().out
    assert "models.train" not in preview and "--training-commit local --screen-gpu 1" in preview
    cards = []

    def usage(gpu):
        cards.append(gpu)
        return dict(gpu_uuid="card-1", free_mib=31000, compute_processes=0, utilization_pct=0)

    def launch(cmd, *, env, **kwargs):
        assert cmd[2] == "tools.screen_run3a" and env["CUDA_VISIBLE_DEVICES"] == "card-1"
        save_json(root / "Run3-A_screen_report.json", dict(status="completed", plan=plan,
                  training_commit="local", code_commit="screen-rev", screen_gpu=1))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(queue_run, "gpu_usage", usage)
    monkeypatch.setattr(queue_run.subprocess, "run", launch)
    monkeypatch.setattr(queue_run.time, "sleep", lambda delay: None)
    queue_run.main(args)
    assert cards == [1, 1]
    state = json.loads((root / "Run3-A_queue_state.json").read_text())
    assert state["status"] == "completed" and state["gpu"] == 1 and state["training_gpu"] == 0


def test_run3c_resume_and_screen_share_physical_gpu_one(tmp_path, queue, monkeypatch):
    plan, args = queue
    plan.update(run="Run3-C", variants=["a2"], seeds=[36], mixed_weight=.03,
                gpu=1, train_min_free_mib=8192, min_free_mib=4096)
    save_json(Path(args[1]), plan)
    with pytest.raises(ValueError, match="physical GPU 1"):
        queue_run.main([*args[:-2], "--gpu", "0", "--dry-run"])
    with pytest.raises(ValueError, match="--screen-from"):
        queue_run.main([*args, "--screen-from", "local", "--status"])

    root = tmp_path / "out" / plan["version"]
    store(tmp_path, plan, "a2", 36, 5)
    events = []
    samples = iter([8191, 8192, 4095, 4096, 4096])

    def reference(current, outputs, checkpoints):
        assert current == plan and outputs == tmp_path / "out" and checkpoints == tmp_path / "weights"
        events.append("reference")

    def usage(gpu):
        assert gpu == 1
        return dict(gpu_uuid="card-1", free_mib=next(samples), compute_processes=2, utilization_pct=97)

    def launch(cmd, *, env, **kwargs):
        assert env["CUDA_VISIBLE_DEVICES"] == "card-1"
        events.append(cmd[2])
        if cmd[2] == "models.train":
            assert cmd[cmd.index("--resume") + 1] == "auto" and cmd[cmd.index("--variant") + 1] == "a2"
            store(tmp_path, plan, "a2", 36, plan["steps"])
        elif events.count("tools.screen_run3c") == 1:
            return SimpleNamespace(returncode=8)
        else:
            save_json(root / "Run3-C_screen_report.json", dict(status="completed", plan=plan, code_commit="local"))
        return SimpleNamespace(returncode=0)

    monkeypatch.setitem(sys.modules, "tools.screen_run3c", SimpleNamespace(check_reference=reference))
    monkeypatch.setattr(queue_run, "gpu_usage", usage)
    monkeypatch.setattr(queue_run.subprocess, "run", launch)
    monkeypatch.setattr(queue_run.time, "sleep", events.append)
    with pytest.raises(RuntimeError, match="screen exit=8"):
        queue_run.main(args)
    queue_run.main(args)
    assert events == ["reference", 60, "models.train", 60, "tools.screen_run3c", "reference", "tools.screen_run3c"]
    state = json.loads((root / "Run3-C_queue_state.json").read_text())
    assert state["status"] == "completed" and state["gpu"] == 1
