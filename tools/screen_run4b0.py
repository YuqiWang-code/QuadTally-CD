"""Confirm the five locked Run4-A arms on two new seeds and replay seed 36."""

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.data import ChangeDataset
from models.data.dataset import _read_rgb
from models.experiment import check_plan_device, code_commit, run_path, save_json
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools import run4a_plan, run4b0_plan
from tools.queue_run import now
from tools.run2a_source_pairs import COUNTS
from tools.run4a_eval import evaluate_paths
from tools.run4b0_decision import decide
from tools.screen_run2b import load_phase
from tools.screen_run4a import check_replay, reference

CHOSEN = "a2_c3"


class CalibrationPairs:
    """One unaugmented RGB pair per training source, without reading masks."""

    def __init__(self, train, calibration):
        groups = defaultdict(list)
        for name in train.names:
            groups[name.rsplit("_", 1)[0]].append(name)
        if len(groups) != calibration["sources"] or any(len(g) != 16 for g in groups.values()):
            raise ValueError("Expected 16 training tiles per calibration source")
        rng = np.random.default_rng(calibration["seed"])
        self.names = [sorted(groups[key])[rng.integers(16)] for key in sorted(groups)]
        rng.shuffle(self.names)
        self.train = train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        return tuple(_read_rgb(self.train.directory / phase / name, *self.train.stats[phase]).contiguous()
                     for phase in ("A", "B"))


@torch.inference_mode()
def recalibrate(models, loader, device, expected_layers):
    """Update only early BN buffers on copies. DropPath stays disabled."""
    copies = deepcopy(models)
    encoders = [getattr(model, "backbone", model) for model in copies.values()]
    for enc in encoders:
        enc.eval()
        layers = [bn for block in (enc.conv_1, enc.encoder1, enc.encoder2)
                  for bn in block.modules() if isinstance(bn, torch.nn.BatchNorm2d)]
        if len(layers) != expected_layers:
            raise ValueError("Unexpected early BN layout")
        for bn in layers:
            bn.reset_running_stats()
            bn.momentum = None
            bn.train()
    for a, b in loader:
        x = torch.cat((a, b)).to(device)
        for enc in encoders:
            h = enc.encoder1(enc.conv_1(x))
            enc.encoder2(F.max_pool2d(h, 2))
    return {arm: model.eval() for arm, model in copies.items()}


def check_reference(plan, outputs, checkpoints):
    run4b0_plan.validate_plan(plan)
    ref = plan["reference"]
    prior = run4a_plan.read(outputs / ref["version"] / "Run4-A_screen_report.json")
    old = prior["plan"]
    run4a_plan.validate_plan(old)
    if (prior["status"] != "completed" or not prior["pairing"]["passed"]
            or prior["split"] != "val" or prior["step"] != plan["steps"]
            or prior["code_commit"] != ref["code_commit"] or prior["selection"]["chosen"] != CHOSEN
            or prior["selection"] != run4a_plan.selection_record(old, ref["code_commit"], prior["training"])):
        raise ValueError("Expected the original paired Run4-A C3 selection and validation report")
    trained = run4a_plan.completed_stage(old, outputs, ref["code_commit"], plan["variants"])
    for arm, summary in trained.items():
        rel = run_path(old, arm, plan["dataset"], ref["seed"])
        if prior["training"][arm] != summary:
            raise ValueError(f"Archived Run4-A summary mismatch: {arm}")
        if not (checkpoints / rel / "last.pth").is_file():
            raise FileNotFoundError(checkpoints / rel / "last.pth")
    names = reference(old, outputs)["source_pairs"]["sources"]
    return prior, names


def check_configs(configs, originals):
    fields = ("initialization", "pretrained_scope", "normalization", "workers", "training_pairs",
              "validation_pairs", "pretrained", "recompute_high_res", "device", "physical_gpu")
    for arm, config in configs.items():
        if any(config[key] != originals[arm][key] for key in fields):
            raise ValueError(f"{arm}: different preprocessing, device or pretrained transfer from Run4-A")


def screen(plan, outputs, checkpoints, data_root, device):
    check_plan_device(plan, device)
    prior, names = check_reference(plan, outputs, checkpoints)
    revision = code_commit()
    ref = plan["reference"]
    arms = plan["variants"]
    training, metrics, rows = {}, {}, {}
    for seed in plan["confirmation_seeds"]:
        historical = seed == ref["seed"]
        phase = prior["plan"] if historical else plan
        commit = prior["code_commit"] if historical else revision
        training[seed] = ({arm: prior["training"][arm] for arm in arms} if historical else
                          run4b0_plan.completed_stage(plan, outputs, commit, arms, seed))
        configure_seed(seed, True)
        models, configs = load_phase({**phase, "seeds": [seed], "variants": arms},
                                     outputs, checkpoints, commit, device)
        if historical:
            originals = configs
            norm = configs["a2"]["normalization"]
            data = ChangeDataset(data_root, plan["dataset"], "val", normalization=norm)
            train = ChangeDataset(data_root, plan["dataset"], "train", normalization=norm)
            if run4a_plan.check_tiles(data.names, plan["validation_pairs"]) != names:
                raise ValueError("Source list differs from the Run4-A validation split")
            run4a_plan.check_tiles(train.names, plan["training_pairs"])
            loader = DataLoader(data, batch_size=plan["batch_size"], num_workers=2)
            cal = plan["calibration"]
            calibration = DataLoader(CalibrationPairs(train, cal), batch_size=cal["pairs_per_batch"], num_workers=2)
        check_configs(configs, originals)
        for arm, model in models.items():
            count = sum(p.numel() for p in model.parameters())
            if (count >= plan["gates"]["max_parameters_exclusive"] or count != training[seed][arm]["parameters"]
                    or count != prior["costs"][arm]["parameters"]):
                raise ValueError(f"{arm}: parameter count changed or exceeded limit")
        calibrated = recalibrate(models, calibration, device, cal["bn_layers"])
        scores, counts = evaluate_paths(models, loader, device, CHOSEN, calibrated=calibrated)
        pairing = check_replay(training[seed], scores, counts)
        if not pairing["passed"]:
            raise ValueError(f"Seed {seed}: validation replay mismatch {pairing['mismatches']}")
        if historical:
            for name, score in scores.items():
                if not name.endswith("_bn") and any(score[k] != prior["metrics"][name][k] for k in COUNTS):
                    raise ValueError(f"Run4-A frozen replay mismatch: {name}")
        metrics[seed], rows[seed] = scores, counts
        print(f"Seed {seed}: {len(scores)} paths paired on {len(names)} sources", flush=True)
        del models, calibrated

    decision = decide(metrics, rows, plan)
    report = {"plan": plan, "code_commit": revision, "status": "completed", "split": "val",
              "step": plan["steps"], "tiles": len(data), "physical_gpu": plan["gpu"],
              "training": training, "metrics": metrics, "pairing": {"passed": True, "n_sources": len(names)},
              "decision": decision, "completed_at": now()}
    save_json(outputs / plan["version"] / "Run4-B0_screen_report.json", report)
    print("Decision:", decision["action"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=run4b0_plan.PLAN)
    parser.add_argument("--outputs", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--checkpoints", type=Path, default=CKPT_ROOT)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--check-reference", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan = run4a_plan.read(args.plan)
    if args.check_reference:
        prior, _ = check_reference(plan, args.outputs, args.checkpoints)
        print("Paired Run4-A archive:", prior["code_commit"])
        return
    screen(plan, args.outputs, args.checkpoints, args.data_root, torch.device(args.device))


if __name__ == "__main__":
    main()
