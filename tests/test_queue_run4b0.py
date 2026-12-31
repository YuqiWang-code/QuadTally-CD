"""Exercise the fixed C3 replication queue with simulated training artifacts."""

from types import SimpleNamespace

import pytest

from models.experiment import run_path, save_json, training_spec
from tools import queue_run, run4b0_plan


@pytest.fixture
def replica(tmp_path, monkeypatch):
    plan = run4b0_plan.read(run4b0_plan.PLAN)
    plan["approved"] = True
    path = tmp_path / "plan.json"
    save_json(path, plan)
    outputs, weights = tmp_path / "outputs", tmp_path / "weights"
    args = ["--plan", str(path), "--output-root", str(outputs), "--checkpoint-root", str(weights),
            "--poll-seconds", "15"]
    monkeypatch.setattr(queue_run, "code_commit", lambda: "same-release")
    checks = []

    def check_reference(current, out, ckpt):
        assert current == plan and out == outputs and ckpt == weights
        checks.append(current["reference"]["seed"])

    def screen(name):
        assert name == "tools.screen_run4b0"
        return SimpleNamespace(check_reference=check_reference)

    monkeypatch.setattr(queue_run, "import_module", screen)

    def save(arm, seed, step):
        rel = run_path(plan, arm, plan["dataset"], seed)
        out, folder = outputs / rel, weights / rel
        cfg = {**training_spec(plan, arm, plan["dataset"], seed), "code_commit": "same-release"}
        save_json(out / "config.json", cfg)
        save_json(out / "summary.json", {**cfg, "step": step})
        (out / "train_log.csv").write_text(f"step\n{step}\n")
        folder.mkdir(parents=True, exist_ok=True)
        for file in ("best.pth", "last.pth"):
            (folder / file).touch()
        for point in run4b0_plan.tail_steps(plan):
            if point <= step:
                run4b0_plan.tail_path(folder, point, plan).touch()
        return folder

    return plan, args, outputs / plan["version"], checks, save


def test_preview_fixed_order_and_physical_card(replica, capsys):
    plan, args, root, checks, _ = replica
    queue_run.main([*args, "--dry-run"])
    preview = capsys.readouterr().out
    assert "gpu=0 tasks=10" in preview
    assert preview.count("--resume auto") == 10 and preview.count("tools.screen_run4b0") == 1
    assert "selection" not in preview and "seed36" not in preview
    with pytest.raises(ValueError, match="physical GPU 0"):
        queue_run.main([*args, "--gpu", "1"])
    assert not root.exists() and not checks


def test_retry_resume_and_final_screen(replica, monkeypatch):
    plan, args, root, checks, save = replica
    jobs = [(arm, seed) for seed in (42, 73) for arm in ("a0", "a2", "a2_c3", "a2_d", "a2_c3d")]
    for arm, seed in jobs[:4]:
        save(arm, seed, 49500)
    save(*jobs[4], 44000)
    report = root / "Run4-B0_screen_report.json"
    pauses, events = [], []
    samples = iter([6000, 6656, 6656, *([8000] * 5), 4096, 4096])

    def usage(gpu):
        assert gpu == 0
        return dict(gpu_uuid="gpu-zero", free_mib=next(samples), utilization_pct=100, compute_processes=2)

    def run(cmd, *, env, stdout, **kwargs):
        assert checks and env["CUDA_VISIBLE_DEVICES"] == "gpu-zero"
        if "models.train" in cmd:
            pair = cmd[cmd.index("--variant") + 1], int(cmd[cmd.index("--seed") + 1])
            assert cmd[cmd.index("--resume") + 1] == "auto"
            events.append(pair)
            if len(events) == 1:
                print("torch.OutOfMemoryError: CUDA out of memory.", file=stdout)
                return SimpleNamespace(returncode=1)
            save(*pair, 49500)
        else:
            assert "tools.screen_run4b0" in cmd and cmd[cmd.index("--device") + 1] == "cuda"
            events.append("screen")
            if events.count("screen") == 1:
                return SimpleNamespace(returncode=7)
            save_json(report, {"status": "completed", "plan": plan, "code_commit": "same-release",
                               "pairing": {"passed": True}})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(queue_run, "gpu_usage", usage)
    monkeypatch.setattr(queue_run.time, "sleep", pauses.append)
    monkeypatch.setattr(queue_run.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="screen exit=7"):
        queue_run.main(args)
    queue_run.main(args)
    queue_run.main(args)
    assert checks == [36, 36, 36] and pauses == [15, 15]
    assert events == [jobs[4], *jobs[4:], "screen", "screen"]
    state = run4b0_plan.read(root / "Run4-B0_queue_state.json")
    assert state["status"] == "completed" and state["skipped"]
    assert state["total"] == len(state["completed"]) == 10
    log = (root / "Run4-B0_logs/queue.log").read_text()
    assert "resume" in log and "cuda_oom" in log
    save_json(report, {**run4b0_plan.read(report), "pairing": {"passed": False}})
    with pytest.raises(RuntimeError, match="report-mismatch"):
        queue_run.main(args)


def test_missing_tail_weights_block_completion(replica):
    plan, args, root, checks, save = replica
    folder = save("a0", 42, 49500)
    (folder / "val_44000.pth").unlink()
    with pytest.raises(RuntimeError, match="missing-tail-44000"):
        queue_run.main(args)
    state = run4b0_plan.read(root / "Run4-B0_queue_state.json")
    assert state["status"] == "failed" and state["completed"] == []
