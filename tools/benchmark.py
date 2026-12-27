"""Time the batch-one FP32 inference path on a resident pair of RGB tensors."""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from models.build import load_model
from models.complexity import complexity
from models.experiment import code_commit, save_json
from models.innovations import ShiftStudent
from models.model import TRAIN_VARIANTS, build_model, predict


def peak_rss_mib():
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes as wt

        class Memory(ct.Structure):
            _fields_ = [("cb", wt.DWORD), ("page_faults", wt.DWORD),
                        ("peak_working_set", ct.c_size_t), ("rest", ct.c_size_t * 7)]
        mem = Memory()
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wt.HANDLE
        get_info = ct.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        get_info.argtypes = [wt.HANDLE, ct.POINTER(Memory), wt.DWORD]
        if not get_info(kernel.GetCurrentProcess(), ct.byref(mem), ct.sizeof(mem)):
            raise ct.WinError(ct.get_last_error())
        return mem.peak_working_set / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


@torch.inference_mode()
def inference_path(model, mode, size, student):
    stats = complexity(model, size)
    passes = 2 if mode == "dual" else 1
    stats["conv_macs"] *= passes
    if student is not None:
        stats["parameters"] += sum(p.numel() for p in student.parameters())
        stats["conv_macs"] += (size // 2)**2 * sum(
            layer.in_channels * layer.out_channels for layer in student.modules()
            if isinstance(layer, torch.nn.Conv2d)
        )

    def forward(a, b):
        if mode == "dual":
            return model.dual_view_scores(a, b)
        result = predict(model, a, b)
        p = result["logits"].sigmoid()
        if student is not None:
            p = p + F.interpolate(student(result), scale_factor=2, mode="nearest")
        return p

    return {**stats, "passes": passes}, forward


@torch.inference_mode()
def measure(paths, mode, device, size, warmup, runs):
    a, b = torch.randn(2, 1, 3, size, size, device=device)
    cuda = device.type == "cuda"
    indices = list(range(len(paths)))
    times = [[] for _ in paths]
    peaks = [0] * len(paths)
    for _ in range(warmup):
        for _, forward in paths:
            forward(a, b)
    if cuda:
        torch.cuda.synchronize(device)
        resident = torch.cuda.memory_allocated(device)
    for step in range(runs):
        for i in indices if step % 2 == 0 else reversed(indices):
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter_ns()
            paths[i][1](a, b)
            if cuda:
                torch.cuda.synchronize(device)
            times[i].append((time.perf_counter_ns() - start) / 1e6)
            if cuda:
                peaks[i] = max(peaks[i], torch.cuda.max_memory_allocated(device))
    settings = {"device": str(device), "torch": str(torch.__version__),
            "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES") if cuda else None,
            "hardware": torch.cuda.get_device_name(device) if cuda else platform.processor() or platform.machine(),
            "threads": torch.get_num_threads(), "mode": mode, "batch_size": 1,
            "precision": "fp32", "input": "synthetic_resident_rgb_pair", "warmup": warmup, "runs": runs,
            "schedule": "interleaved" if len(paths) > 1 else "sequential"}
    for (stats, _), samples, peak in zip(paths, times, peaks):
        yield {**settings, **stats, "p50_ms": statistics.median(samples),
               "p95_ms": statistics.quantiles(samples, n=100, method="inclusive")[94],
               "pairs_per_second": 1000 / statistics.mean(samples),
               "peak_mib": peak / 2**20 if cuda else peak_rss_mib(),
               "forward_extra_mib": (peak - resident) / 2**20 if cuda else None,
               "memory_scope": "cuda_allocated_all_resident_models" if cuda else "process_lifetime_rss"}


def trained(path, device):
    model, ckpt = load_model(path, device)
    info = {k: ckpt[k] for k in ("variant", "dataset", "version", "run", "seed", "step")}
    return model, {**info, "checkpoint": str(path), "training_commit": ckpt.get("code_commit")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--variant", choices=(*TRAIN_VARIANTS, "a5_17"))
    parser.add_argument("--baseline", type=Path, help="Interleave single-view runs with this checkpoint")
    parser.add_argument("--baseline-output", type=Path)
    parser.add_argument("--mode", choices=["single", "dual", "student"], default="single")
    parser.add_argument("--student", type=Path, help="ShiftStudent state_dict for a trained student")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 2 or args.warmup < 1:
        parser.error("Use at least one warm-up and two timed iterations")
    torch.set_num_threads(args.threads)
    torch.manual_seed(36)
    device = torch.device(args.device)
    if args.baseline or args.baseline_output:
        if (not args.baseline or not args.baseline_output or not args.checkpoint
                or args.mode != "single" or args.output == args.baseline_output):
            parser.error("Paired timing needs two checkpoints and two distinct single-view output paths")
    if args.checkpoint:
        model, source = trained(args.checkpoint, device)
        variant = source["variant"]
    else:
        variant = args.variant
        model = build_model(variant).eval().to(device)
        source = {"variant": variant, "checkpoint": None}
    if args.mode == "dual" and not hasattr(model, "dual_view_scores"):
        parser.error("Dual-view inference requires a2, a5 or a5_17")
    if args.student and args.mode != "student":
        parser.error("Use --mode student with --student")
    student = None
    if args.mode == "student":
        if variant != "a5_17" or (args.checkpoint and not args.student):
            parser.error("Use a5_17 and supply --student when benchmarking a trained checkpoint")
        student = ShiftStudent().eval().to(device)
        if args.student:
            student.load_state_dict(torch.load(args.student, map_location="cpu", weights_only=True))
            source["student_checkpoint"] = str(args.student)
    paths = [inference_path(model, args.mode, args.size, student)]
    targets = [(args.output, source)]
    if args.baseline:
        control, info = trained(args.baseline, device)
        paths.append(inference_path(control, "single", args.size, None))
        targets.append((args.baseline_output, info))
    revision = code_commit()
    results = measure(paths, args.mode, device, args.size, args.warmup, args.runs)
    for (output, meta), result in zip(targets, results):
        result.update(code_commit=revision, **meta)
        save_json(output, result)
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
