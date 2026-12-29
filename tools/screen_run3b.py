"""Fit a frozen A2-low count head, lock B3 on dev, then replay the paired validation sources."""

import argparse
from collections import Counter
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.complexity import complexity
from models.data import ChangeDataset
from models.data.split import levir_partition
from models.experiment import ROOT, check_plan_device, code_commit, run_path, save_json
from models.innovations.run2a import FrozenReadout
from models.innovations.run3b import CountHead, DecisionModel, fit_head, masks
from models.model import predict
from models.resume import save_weights
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools.benchmark import measure
from tools.queue_run import gpu_usage, lock_queue, now
from tools.run2a_source_pairs import COUNTS
from tools.run3b_decision import BOOTSTRAP, GATES, decide, select_tau, summarize_pairs
from tools.run3b_eval import evaluate
from tools.screen_run2b import load_phase, read

PLAN = ROOT / "docs/experiments/v1_quadtally/Run3-B_plan.json"
REPLAY = {"b0": "a2_low", "a0": "a0", "a1": "a1", "a2_on": "a2_on",
          "a2_off": "a2_off", "a5_beta0_on": "a5_beta0_on"}


def load_frozen(plan, outputs, checkpoints, device):
    root = outputs / plan["version"]
    archive = read(root / "Run3-A_screen_report.json")
    low = archive["plan"]
    off = read(root / "Run2-B_screen_report.json")
    revisions = {**low["reference"], "Run3-A": archive["training_commit"], "screen": archive["code_commit"]}
    if (archive["status"] != "completed" or not archive["pairing"]["passed"] or archive["split"] != "val"
            or revisions != plan["reference"] or off["code_commit"] != revisions["Run2-B"]
            or any(low[k] != plan[k] for k in ("seeds", "partition", "dataset", "batch_size", "steps", "threshold"))
            or low["mixed_weight"] != .01 or plan["seeds"] != [36] or plan["threshold"] != .5
            or not plan["approved"] or plan["run"] != "Run3-B" or plan["backbone_updates"] != 0
            or plan["gpu"] != 1 or plan["candidate"] != "b3" or plan["paths"] != ["b0", "b1", "b2", "b3"]
            or plan["bootstrap"] != BOOTSTRAP or plan["gates"] != GATES):
        raise ValueError("Run3-B requires the paired Run3-A archive and frozen A2-low protocol")
    models, normalization = {}, None
    for phase, names in (
        (low, {"a2": "a2_low"}),
        (off["plan"], {"a2": "a2_off"}),
        (off["reference_plan"], {"a0": "a0", "a1": "a1", "a2": "a2_on", "a5": "a5_beta0_on"}),
    ):
        revision = revisions[phase["run"]]
        loaded, configs = load_phase({**phase, "variants": list(names)}, outputs, checkpoints, revision, device)
        for arm, key in names.items():
            info = archive["training"]["a5_on" if arm == "a5" else key]
            normalization = normalization or configs[arm]["normalization"]
            if (info["code_commit"] != revision or info["step"] != plan["steps"]
                    or normalization != configs[arm]["normalization"]):
                raise ValueError(f"Run3-B reference mismatch: {key}")
            model = loaded[arm].requires_grad_(False).eval()
            models[key] = FrozenReadout(model, 0) if arm in ("a2", "a5") and key != "a2_low" else model
    return archive, models, normalization


def sources(names, expected, device):
    counts = Counter(name.rsplit("_", 1)[0] for name in names)
    if device.type == "cuda" and (len(counts) != expected or set(counts.values()) != {16}):
        raise ValueError(f"Expected {expected} LEVIR sources with 16 tiles each")
    return sorted(counts)


@torch.no_grad()
def fit(model, loader, device, iterations):
    features, labels = [], []
    for a, b, y in loader:
        features.append(model.position_features(a.to(device), b.to(device))[1])
        labels.append(F.pixel_unshuffle(y[:, None].to(device), 2).sum(1).long())
    h, k = torch.cat(features), torch.cat(labels)
    del features, labels
    return fit_head(h, k, max_iter=iterations)


def predictor(models, head, taus, *, dev):
    @torch.inference_mode()
    def forward(a, b):
        values, gated = masks(models["a2_low"](a, b), head, taus)
        if dev:
            result = {"b0": values["b0"], **{f"tau_{i}": pred for i, pred in enumerate(gated)}}
        else:
            result = {**values, "b3": gated[0]}
        for arm, model in models.items():
            if arm == "a2_low" or (dev and arm not in ("a1", "a2_on", "a2_off")):
                continue
            logits = predict(model, a, b)["logits"]
            result[arm] = F.pixel_unshuffle(logits, 2).sigmoid() > .5
        return result
    return forward


def freeze(plan, models, data_root, normalization, device, path, revision, mark):
    identity = {"plan": plan, "code_commit": revision}
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if any(saved[key] != value for key, value in identity.items()):
            raise ValueError("Resume from the release that locked the count head")
        head = CountHead()
        head.load_state_dict(saved["head"])
        return head.to(device).requires_grad_(False).eval(), saved["selection"]

    data = ChangeDataset(data_root, plan["dataset"], "train", normalization=normalization)
    data.train = False
    parts = levir_partition(data.names)
    ids = {key: sources(parts[key], n, device) for key, n in (("main", 356), ("fit", 44), ("dev", 45))}
    kwargs = dict(batch_size=plan["batch_size"], num_workers=2 if device.type == "cuda" else 0)
    data.names = parts["fit"]
    mark("fit")
    head, details = fit(models["a2_low"], DataLoader(data, **kwargs), device, plan["fit"]["max_iter"])
    print("Fit:", details, flush=True)
    data.names = parts["dev"]
    mark("dev")
    metrics, _ = evaluate(DataLoader(data, **kwargs), predictor(models, head, plan["taus"], dev=True),
                          device, detailed=False)
    choice = select_tau(metrics, plan["taus"])
    selection = {**choice, "fit": details, "dev_metrics": metrics, "locked_at": now(),
                 "fit_sources": ids["fit"], "dev_sources": ids["dev"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    save_weights(path, {**identity, "selection": selection, "head": head.state_dict()})
    return head, selection


def pairing(archive, metrics, rows, names):
    deltas, mismatches = {}, []
    ref = archive["source_pairs"]
    for name, previous in REPLAY.items():
        expected = archive["metrics"][previous]
        diff = {k: metrics[name][k] - expected[k] for k in (*COUNTS, "tn") if metrics[name][k] != expected[k]}
        if diff:
            deltas[name] = diff
        if rows[name] != ref["counts_by_source"][previous]:
            mismatches.append(name)
    aligned = ref["sources"] == names and list(COUNTS) == ref["columns"]
    return {"passed": aligned and not deltas and not mismatches, "sources_aligned": aligned,
            "reference_paths": REPLAY, "replay_count_deltas": deltas, "source_count_mismatches": mismatches}


def timing_paths(models, head, tau, plan, device):
    settings = plan["benchmark"]
    paths = {}
    for key in ["a0", *plan["paths"]]:
        if key == "a0":
            model = models[key]

            def baseline(a, b):
                return predict(models["a0"], a, b)["logits"][:, 0].sigmoid() > .5
            forward = baseline
        else:
            model = DecisionModel(models["a2_low"], head, key, tau).eval()
            forward = model
        paths[key] = ({**complexity(model, settings["size"]), "passes": 1}, forward)
    return dict(zip(paths, measure(list(paths.values()), "single", device, **settings)))

def screen(plan, outputs, checkpoints, data_root, device, mark=print):
    check_plan_device(plan, device)
    revision = code_commit()
    seed = plan["seeds"][0]
    configure_seed(seed, True)
    mark("references")
    archive, models, stats = load_frozen(plan, outputs, checkpoints, device)
    rel = run_path(plan, "a2", plan["dataset"], seed) / "count_head.pth"
    head, selection = freeze(plan, models, data_root, stats, device, checkpoints / rel, revision, mark)
    tau = selection["tau"]
    print("Locked:", tau, selection["reason"], selection["locked_at"], flush=True)

    mark("val")
    data = ChangeDataset(data_root, plan["dataset"], "val", normalization=stats)
    names = sources(data.names, 64, device)
    loader = DataLoader(data, batch_size=plan["batch_size"], num_workers=2 if device.type == "cuda" else 0)
    metrics, rows = evaluate(loader, predictor(models, head, [tau], dev=False), device)
    matched = pairing(archive, metrics, rows, names)
    mark("paired_bootstrap")
    intervals = summarize_pairs(rows)
    for key, row in metrics.items():
        print(f"{key}: F1={row['f1']:.5%} mixed={row['mixed_f1']:.5%}", flush=True)

    mark("timing")
    configure_seed(seed, False)
    # The worker already owns one CUDA context. Shared timing cannot qualify B3.
    samples = [gpu_usage(plan["gpu"])] if device.type == "cuda" else []
    timing = timing_paths(models, head, tau, plan, device)
    if samples:
        samples.append(gpu_usage(plan["gpu"]))
    shared = any(s["compute_processes"] > 1 for s in samples)
    decision = decide(metrics, {} if shared else timing, matched["passed"])
    report = {
        "status": "completed", "plan": plan, "code_commit": revision, "completed_at": now(),
        "physical_gpu": plan["gpu"] if samples else None, "step": plan["steps"], "tiles": len(data),
        "split": "val", "checkpoint": rel.as_posix(), "training": archive["training"]["a2_low"],
        "selection": selection, "metrics": metrics, "pairing": matched,
        "source_pairs": {**intervals, "columns": COUNTS, "sources": names, "counts_by_source": rows},
        "distance_bands": archive["distance_bands"], "timing": timing, "timing_shared": shared,
        "gpu_samples": samples, "decision": decision,
    }
    save_json(outputs / plan["version"] / "Run3-B_screen_report.json", report)
    print("B3:", decision["candidates"]["b3"]["action"], decision["next_step"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--checkpoints", type=Path, default=CKPT_ROOT)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--check-reference", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan = read(PLAN)
    if args.check_reference:
        _, models, _ = load_frozen(plan, args.outputs, args.checkpoints, torch.device("cpu"))
        print("Frozen checkpoints:", list(models), "step", plan["steps"])
        return
    root = args.outputs / plan["version"]
    logs = root / "Run3-B_logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "queue.lock").open("a+b") as stream:
        lock_queue(stream)
        path = root / "Run3-B_screen_report.json"
        if path.exists():
            report = read(path)
            if report["plan"] != plan or report["status"] != "completed":
                raise ValueError("Existing Run3-B result differs from the registered plan")
            print("Already completed:", report["completed_at"], report["code_commit"])
            return
        state = {"pid": os.getpid(), "gpu": plan["gpu"], "code_commit": code_commit(), "started": now()}

        def mark(task):
            state.update(task=task, updated=now())
            save_json(root / "Run3-B_queue_state.json", state)
            print(state["updated"], task, flush=True)

        try:
            screen(plan, args.outputs, args.checkpoints, args.data_root, torch.device("cuda"), mark)
        except Exception:
            mark("failed")
            raise
        mark("completed")


if __name__ == "__main__":
    main()
