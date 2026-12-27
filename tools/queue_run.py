"""Run a seed-major, single-GPU training queue and recover from saved artifacts."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from models.experiment import ROOT, code_commit, plan_seeds, run_path, save_json


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def lock_queue(stream):
    """Hold one lock for the whole Run, including a surviving Linux trainer."""
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            return ()
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return (stream.fileno(),)
    except (BlockingIOError, PermissionError) as exc:
        raise RuntimeError(f"Queue already active: {stream.name}") from exc


def free_memory(gpu):
    result = subprocess.check_output([
        "nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits",
    ], text=True)
    return int(result.strip())


class Queue:
    def __init__(self, args):
        self.args = args
        self.plan = json.loads(args.plan.read_text(encoding="utf-8"))
        self.revision = code_commit()
        self.root = args.output_root / self.plan["version"]
        self.logs = self.root / (self.plan["run"] + "_logs")
        self.state = self.root / (self.plan["run"] + "_queue_state.json")
        self.jobs = [
            (arm, seed, run_path(self.plan, arm, self.plan["dataset"], seed))
            for seed in plan_seeds(self.plan) for arm in self.plan["variants"]
        ]

    def progress(self, arm, seed, rel):
        out, weights = self.args.output_root / rel, self.args.checkpoint_root / rel
        config = out / "config.json"
        summary = out / "summary.json"
        if config.is_file():
            from models.resume import training_spec
            expected = training_spec(self.plan, arm, self.plan["dataset"], seed)
            saved = json.loads(config.read_text(encoding="utf-8"))
            if saved.get("code_commit") != self.revision:
                return "revision-mismatch"
            if any(saved.get(k) != v for k, v in expected.items()):
                return "config-mismatch"
        if (weights / "last.pth").is_file():
            if (config.is_file() and summary.is_file() and (weights / "best.pth").is_file()
                    and (out / "train_log.csv").is_file()):
                result = json.loads(summary.read_text(encoding="utf-8"))
                if any(result[k] != saved[k] for k in ("version", "run", "variant", "dataset", "seed",
                                                        "steps", "code_commit")):
                    return "summary-mismatch"
                if result["step"] == self.plan["steps"]:
                    return "completed"
            return "resume"
        if summary.exists() or (out / "train_log.csv").exists() or (weights / "best.pth").exists():
            return "missing-last"
        return "pending"

    def command(self, arm, seed):
        a = self.args
        return [sys.executable, "-m", "models.train", "--plan", str(a.plan),
                "--variant", arm, "--dataset", self.plan["dataset"], "--seed", str(seed),
                "--resume", "auto", "--device", "cuda", "--data-root", str(a.data_root),
                "--pretrained", str(a.pretrained), "--output-root", str(a.output_root),
                "--checkpoint-root", str(a.checkpoint_root)]

    def summarize(self):
        return [sys.executable, "-m", "tools.summarize", "--plan", str(self.args.plan),
                "--outputs", str(self.args.output_root)]

    def preview(self):
        print(f"{self.plan['run']} approved={self.plan.get('approved', False)} "
              f"gpu={self.args.gpu} tasks={len(self.jobs)}")
        if self.state.is_file():
            print("Last update:", self.state.read_text(encoding="utf-8"))
        for arm, seed, rel in self.jobs:
            status = self.progress(arm, seed, rel)
            print(rel.parent.name, status)
            if self.args.dry_run and status in ("pending", "resume"):
                print(shlex.join(self.command(arm, seed)))
        if self.args.dry_run:
            print(shlex.join(self.summarize()))

    def record(self, status, task, **details):
        state = {**self.context, "updated": now(), "status": status, "task": task, **details}
        save_json(self.state, state)
        line = f"{state['updated']} {task} {status} {details}"
        print(line, flush=True)
        with (self.logs / "queue.log").open("a", encoding="utf-8") as stream:
            print(line, file=stream)

    def launch(self, task, cmd):
        with (self.logs / f"{task}.log").open("a", encoding="utf-8") as log:
            print(now(), shlex.join(cmd), file=log, flush=True)
            result = subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(self.args.gpu)},
                                    stdout=log, stderr=subprocess.STDOUT, pass_fds=self.lock_fds)
            return result.returncode

    def run(self):
        if self.plan.get("approved") is not True:
            raise ValueError("Plan not approved. Only --dry-run and --status are available.")
        if self.revision == "unversioned" or self.revision.endswith("-dirty"):
            raise ValueError("Launch the paired queue from a committed revision")
        self.logs.mkdir(parents=True, exist_ok=True)
        with (self.logs / "queue.lock").open("a+b") as lock:
            self.lock_fds = lock_queue(lock)
            self.context = {"pid": os.getpid(), "gpu": self.args.gpu, "code_commit": self.revision,
                            "completed": [], "total": len(self.jobs)}
            task = "start"
            try:
                for arm, seed, rel in self.jobs:
                    task = rel.parent.name
                    progress = self.progress(arm, seed, rel)
                    if progress == "completed":
                        self.context["completed"].append(task)
                        self.record("skipped", task)
                        continue
                    if progress not in ("pending", "resume"):
                        raise RuntimeError(f"{task}: {progress}")
                    for attempt in (1, 2):
                        while (free := free_memory(self.args.gpu)) < self.plan["min_free_mib"]:
                            self.record("waiting", task, free_mib=free)
                            time.sleep(self.args.poll_seconds)
                        self.record("running", task, attempt=attempt, start=progress)
                        rc = self.launch(task, self.command(arm, seed))
                        progress = self.progress(arm, seed, rel)
                        if progress == "completed":
                            break
                        if attempt == 2 or progress not in ("pending", "resume"):
                            raise RuntimeError(f"{task}: exit={rc}, artifacts={progress}")
                        self.record("retrying", task, exit_code=rc)
                    self.context["completed"].append(task)
                    self.record("finished", task)
                task = "summary"
                self.record("running", task)
                rc = self.launch(task, self.summarize())
                if rc:
                    raise RuntimeError(f"summary exit={rc}")
                self.record("completed", task)
            except (Exception, KeyboardInterrupt) as exc:
                self.record("failed", task, error=str(exc))
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, action="append", help="Repeat to chain distinct Run budgets")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--output-root", type=Path, default=Path("/home/yqwang/outputs/QuadTally-CD"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("/share_datasets/yqwang/checkpoints/QuadTally-CD"))
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    args.pretrained = args.pretrained or args.checkpoint_root / "pretrained/schanger_small_pretrain.pth"
    plans = args.plan or [ROOT / "docs/experiments/v1_quadtally/Run2_plan.json"]
    queues = [Queue(argparse.Namespace(**{**vars(args), "plan": path})) for path in plans]
    if len({(q.plan["version"], q.plan["run"]) for q in queues}) != len(queues):
        parser.error("Use a distinct Run name for each budget")
    for queue in queues:
        if args.status or args.dry_run:
            queue.preview()
        else:
            queue.run()


if __name__ == "__main__":
    main()
