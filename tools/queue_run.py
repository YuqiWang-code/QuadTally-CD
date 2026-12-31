"""Run a seed-major, single-GPU training queue and recover from saved artifacts."""

import argparse
from datetime import datetime
from importlib import import_module
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from models.experiment import ROOT, code_commit, plan_seeds, run_path, save_json, training_spec
from tools import run4a_plan, run4b0_plan

SCREENS = {"Run2-A": (1, "tools.screen_run2a"), "Run2-B": (0, "tools.screen_run2b"),
           "Run3-A": (0, "tools.screen_run3a"), "Run3-C": (1, "tools.screen_run3c"),
           "Run4-A": (0, "tools.screen_run4a"), "Run4-B0": (0, "tools.screen_run4b0")}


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


def gpu_usage(gpu):
    """Query the physical card before exposing its UUID to a worker."""
    smi = ["nvidia-smi", "-i", str(gpu), "--format=csv,noheader,nounits"]
    line = subprocess.check_output([*smi, "--query-gpu=uuid,memory.free,utilization.gpu"], text=True)
    uuid, free, utilization = line.strip().split(",")
    jobs = subprocess.check_output([*smi, "--query-compute-apps=pid"], text=True)
    return {"gpu_uuid": uuid, "free_mib": int(free), "utilization_pct": int(utilization),
            "compute_processes": len(jobs.strip().splitlines())}


class Queue:
    def __init__(self, args):
        self.args = args
        self.plan = json.loads(args.plan.read_text(encoding="utf-8"))
        self.screening = self.plan["run"] in SCREENS
        self.gpu = self.plan.get("gpu", 0) if args.gpu is None else args.gpu
        if args.screen_from and self.plan["run"] != "Run3-A":
            raise ValueError("--screen-from requires Run3-A")
        if self.screening:
            required, self.screen_module = SCREENS[self.plan["run"]]
            if self.plan.get("gpu") != required or (not args.screen_from and self.gpu != required):
                raise ValueError(f"{self.plan['run']} requires physical GPU {required}")
        self.revision = code_commit()
        self.training_revision = args.screen_from or self.revision
        self.root = args.output_root / self.plan["version"]
        self.logs = self.root / (self.plan["run"] + "_logs")
        self.state = self.root / (self.plan["run"] + "_queue_state.json")
        variants = self.plan["variants"]
        self.candidates = []
        if self.plan["run"] == "Run4-A":
            run4a_plan.validate_plan(self.plan)
            variants = self.plan["first_stage"]
            self.candidates = run4a_plan.COMBOS
        elif self.plan["run"] == "Run4-B0":
            run4b0_plan.validate_plan(self.plan)
        self.jobs = [
            (arm, seed, run_path(self.plan, arm, self.plan["dataset"], seed))
            for seed in plan_seeds(self.plan) for arm in variants
        ]
        self.total = len(self.jobs) + int(bool(self.candidates))

    def combo_job(self, arm):
        if arm not in self.candidates:
            raise ValueError(f"Unexpected Run4-A combination: {arm}")
        seed, = self.plan["seeds"]
        return arm, seed, run_path(self.plan, arm, self.plan["dataset"], seed)

    def progress(self, arm, seed, rel):
        out, weights = self.args.output_root / rel, self.args.checkpoint_root / rel
        config = out / "config.json"
        summary = out / "summary.json"
        if config.is_file():
            expected = training_spec(self.plan, arm, self.plan["dataset"], seed)
            saved = json.loads(config.read_text(encoding="utf-8"))
            if saved.get("code_commit") != self.training_revision:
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
                    if self.plan["run"] == "Run4-B0":
                        for step in run4b0_plan.tail_steps(self.plan):
                            if not run4b0_plan.tail_path(weights, step, self.plan).is_file():
                                return f"missing-tail-{step}"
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
        if self.screening:
            location = (["--training-commit", self.training_revision, "--screen-gpu", str(self.gpu)]
                        if self.args.screen_from else [])
            return [sys.executable, "-m", self.screen_module, "--plan", str(self.args.plan),
                    "--outputs", str(self.args.output_root), "--checkpoints", str(self.args.checkpoint_root),
                    "--data-root", str(self.args.data_root), "--device", "cuda", *location]
        return [sys.executable, "-m", "tools.summarize", "--plan", str(self.args.plan),
                "--outputs", str(self.args.output_root)]

    def screen_progress(self):
        path = self.root / (self.plan["run"] + "_screen_report.json")
        if not path.is_file():
            return "pending"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("status") != "completed":
            return "pending"
        if self.args.screen_from and (report.get("training_commit") != self.training_revision
                                      or report.get("screen_gpu") != self.gpu):
            return "report-mismatch"
        if report.get("code_commit") != self.revision or report.get("plan") != self.plan:
            return "report-mismatch"
        if self.plan["run"] in ("Run4-A", "Run4-B0") and not report["pairing"]["passed"]:
            return "report-mismatch"
        if self.candidates and report["selection"]["combo"] != self.locked_combo():
            return "report-mismatch"
        return "completed"

    def locked_combo(self):
        path = run4a_plan.selection_path(self.plan, self.args.output_root)
        if path.is_file():
            return run4a_plan.read(path)["combo"]
        return None

    def preview(self):
        print(f"{self.plan['run']} approved={self.plan.get('approved', False)} "
              f"gpu={self.gpu} tasks={self.total}")
        if self.state.is_file():
            print("Last update:", self.state.read_text(encoding="utf-8"))
        jobs = self.jobs.copy()
        if self.candidates and (combo := self.locked_combo()):
            print("locked combination:", combo)
            jobs.append(self.combo_job(combo))
        for arm, seed, rel in jobs:
            status = self.progress(arm, seed, rel)
            print(rel.parent.name, status)
            if self.args.screen_from and status != "completed":
                raise RuntimeError(f"Screen requires completed training: {rel} ({status})")
            if self.args.dry_run and status in ("pending", "resume"):
                print(shlex.join(self.command(arm, seed)))
        if len(jobs) < self.total:
            print("stage 2: select exactly one after stage 1:", ", ".join(self.candidates))
        screen = self.screen_progress() if self.screening else "pending"
        if self.screening:
            print("screen", screen)
        if self.args.dry_run and screen == "pending":
            print(shlex.join(self.summarize()))

    def record(self, status, task, **details):
        state = {**self.context, "updated": now(), "status": status, "task": task, **details}
        save_json(self.state, state)
        line = f"{state['updated']} {task} {status} {details}"
        print(line, flush=True)
        with (self.logs / "queue.log").open("a", encoding="utf-8") as stream:
            print(line, file=stream)

    def launch(self, task, cmd):
        path = self.logs / f"{task}.log"
        failures = 0
        while True:
            with path.open("a", encoding="utf-8") as log:
                visible = self.context.get("gpu_uuid", str(self.gpu))
                print(now(), f"CUDA_VISIBLE_DEVICES={visible}", shlex.join(cmd), file=log, flush=True)
                start = log.tell()
                result = subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": visible},
                                        stdout=log, stderr=subprocess.STDOUT, pass_fds=self.lock_fds)
            if not result.returncode or self.plan["run"] not in ("Run4-A", "Run4-B0"):
                return result.returncode
            # A co-tenant can grow after the free-memory sample. Only requeue a CUDA allocation failure.
            with path.open("rb") as log:
                log.seek(max(start, path.stat().st_size - 8192))
                if b"CUDA out of memory" not in log.read():
                    return result.returncode
            failures += 1
            self.record("waiting", task, reason="cuda_oom", allocation_failures=failures)
            time.sleep(self.args.poll_seconds)
            # A second OOM at the same occupancy needs more headroom before relaunch.
            extra_mib = 1024 * min(failures - 1, 6)
            self.record("running", task, start="requeued", **self.prepare_gpu(task, extra_mib))

    def prepare_gpu(self, task, extra_mib=0):
        """Run3-C and the Run4 queues allow shared-card validation."""
        require_idle = task == "screen" and self.plan["run"] not in ("Run3-C", "Run4-A", "Run4-B0")
        minimum = self.plan["min_free_mib"]
        if self.screening and task != "screen":
            minimum = self.plan.get("train_min_free_mib", 0)
        minimum += extra_mib
        idle_samples = 0
        while True:
            if self.screening:
                usage = gpu_usage(self.gpu)
                self.context["gpu_uuid"] = usage.pop("gpu_uuid")
            else:
                usage = {"free_mib": free_memory(self.gpu)}
            available = usage["free_mib"] >= minimum
            if require_idle:
                available = available and not usage["compute_processes"] and usage["utilization_pct"] <= 5
            idle_samples = idle_samples + 1 if available else 0
            if idle_samples >= (2 if require_idle else 1):
                return usage
            usage["idle_samples"] = idle_samples
            self.record("waiting", task, **usage)
            time.sleep(self.args.poll_seconds)

    def run(self):
        if self.plan.get("approved") is not True:
            raise ValueError("Plan not approved. Only --dry-run and --status are available.")
        if self.revision == "unversioned" or self.revision.endswith("-dirty"):
            raise ValueError("Launch the paired queue from a committed revision")
        self.logs.mkdir(parents=True, exist_ok=True)
        with (self.logs / "queue.lock").open("a+b") as lock:
            self.lock_fds = lock_queue(lock)
            self.context = {"pid": os.getpid(), "gpu": self.gpu, "code_commit": self.revision,
                            "completed": [], "total": self.total}
            if self.args.screen_from:
                self.context.update(training_commit=self.training_revision, training_gpu=self.plan["gpu"])
            task = "start"
            try:
                if self.plan["run"] == "Run4-A":
                    import_module(self.screen_module).reference(self.plan, self.args.output_root)
                if self.plan["run"] in ("Run2-B", "Run3-A", "Run3-C", "Run4-B0"):
                    import_module(self.screen_module).check_reference(
                        self.plan, self.args.output_root, self.args.checkpoint_root)
                for index in range(self.total):
                    if index < len(self.jobs):
                        arm, seed, rel = self.jobs[index]
                    else:
                        task = "selection"
                        combo = run4a_plan.lock_selection(self.plan, self.args.output_root, self.revision)
                        arm, seed, rel = self.combo_job(combo)
                        self.context["combo"] = combo
                        self.record("selected", task)
                    task = rel.parent.name
                    progress = self.progress(arm, seed, rel)
                    if progress == "completed":
                        self.context["completed"].append(task)
                        self.record("skipped", task)
                        continue
                    if self.args.screen_from or progress not in ("pending", "resume"):
                        raise RuntimeError(f"{task}: {progress}")
                    for attempt in (1, 2):
                        usage = self.prepare_gpu(task)
                        self.record("running", task, attempt=attempt, start=progress, **usage)
                        rc = self.launch(task, self.command(arm, seed))
                        progress = self.progress(arm, seed, rel)
                        if progress == "completed":
                            break
                        if attempt == 2 or progress not in ("pending", "resume"):
                            raise RuntimeError(f"{task}: exit={rc}, artifacts={progress}")
                        self.record("retrying", task, exit_code=rc)
                    self.context["completed"].append(task)
                    self.record("finished", task)
                task = "screen" if self.screening else "summary"
                if self.screening:
                    status = self.screen_progress()
                    if status == "completed":
                        self.record("completed", task, skipped=True)
                        return
                    if status != "pending":
                        raise RuntimeError(f"screen: {status}")
                    self.prepare_gpu(task)
                self.record("running", task)
                rc = self.launch(task, self.summarize())
                if rc or (self.screening and self.screen_progress() != "completed"):
                    raise RuntimeError(f"{task} exit={rc}, see {self.logs / (task + '.log')}")
                self.record("completed", task)
            except (Exception, KeyboardInterrupt) as exc:
                self.record("failed", task, error=str(exc))
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, action="append", help="Repeat to chain distinct Run budgets")
    parser.add_argument("--gpu", type=int, help="Physical card index, defaults to plan GPU or 0")
    parser.add_argument("--screen-from", metavar="TRAINING_COMMIT",
                        help="Only evaluate completed Run3-A weights from this revision on --gpu")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--output-root", type=Path, default=Path("/home/yqwang/outputs/QuadTally-CD"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("/share_datasets/yqwang/checkpoints/QuadTally-CD"))
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.poll_seconds < 1:
        parser.error("Polling interval must be positive")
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
