"""Post-hoc Run3-A diagnostic: hold true count fixed and measure within-cell ranking."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.data import ChangeDataset
from models.experiment import check_plan_device, code_commit, save_json
from models.innovations.run3a import center_correction
from models.train import CKPT_ROOT, OUTPUT_ROOT, configure_seed
from tools.screen_run2b import load_phase, read
from tools.screen_run3a import PLAN, check_reference, references


def top_k(scores, count):
    """Break exact ties in row-major order, matching pixel_unshuffle."""
    order = scores.argsort(dim=1, descending=True, stable=True)
    return order.argsort(dim=1) < count[:, None]


def cell_counts(scores, truth):
    """Rows contain a mixed cell's four logits and four binary labels."""
    count = truth.sum(1)
    selected = top_k(scores, count)
    hits = (selected & truth).sum(1)
    predicted = (scores.sigmoid() > .5).sum(1)
    totals = []
    for k in (1, 2, 3):
        region = count == k
        totals.append(torch.stack((region.sum(), (hits * region).sum(), ((hits == k) & region).sum(),
                                   ((predicted == k) & region).sum(), ((predicted - k).abs() * region).sum())))
    return torch.stack(totals), selected


@torch.inference_mode()
def diagnose(outputs, checkpoints, data_root, device):
    plan = read(PLAN)
    root = outputs / plan["version"]
    report = read(root / "Run3-A_screen_report.json")
    if report["plan"] != plan or not report["pairing"]["passed"] or report["split"] != "val":
        raise ValueError("Expected the paired Run3-A validation report")
    check_plan_device({**plan, "gpu": report["screen_gpu"]}, device)
    configure_seed(36, True)
    archive = check_reference(plan, outputs, checkpoints)
    groups = dict(references(archive, outputs, checkpoints, device))
    groups["low"] = load_phase(plan, outputs, checkpoints, report["training_commit"], device)
    data = ChangeDataset(data_root, plan["dataset"], "val", normalization=groups["low"][1]["a2"]["normalization"])
    loader = DataLoader(data, batch_size=plan["batch_size"], num_workers=2)
    totals, changed = {}, {}
    for a, b, y in loader:
        a, b, y = a.to(device), b.to(device), y.to(device)
        target = F.pixel_unshuffle(y[:, None], 2).movedim(1, -1).bool()
        mixed = target.any(-1) & ~target.all(-1)
        truth = target[mixed]
        for level, (models, _) in groups.items():
            for arm in ("a2", "a5"):
                raw = models[arm](a, b)
                paths = {"a2": raw["u"]} if arm == "a2" else {
                    "a5_beta0": raw["u"], "a5_center": center_correction(raw["u"], raw["z"]), "a5": raw["z"]}
                base = None
                for path, logits in paths.items():
                    key = path + "_" + level
                    counts, selected = cell_counts(logits.movedim(1, -1)[mixed], truth)
                    totals[key] = totals.get(key, 0) + counts
                    if base is None:
                        base = selected
                    else:
                        changed[key] = changed.get(key, 0) + (selected != base).any(1).sum()
    result = {}
    for key, counts in totals.items():
        cells, hits, exact, same_count, count_error = counts.sum(0).tolist()
        positives = sum(k * row[0] for k, row in enumerate(counts.tolist(), 1))
        m = report["metrics"][key]
        if (cells != m["mixed_cells"] or positives != m["mixed_tp"] + m["mixed_fn"]
                or count_error != round(m["mixed_count_mae"] * cells)):
            raise ValueError(f"Mixed-cell totals differ from the original evaluation for {key}")
        result[key] = dict(mixed_cells=cells, positives=positives, top_k_hits=hits,
                           top_k_hit_rate=hits / positives, exact_set_rate=exact / cells,
                           threshold_count_accuracy=same_count / cells, by_k=counts.tolist())
        if key in changed:
            result[key]["sets_changed_vs_beta0"] = int(changed[key])
        print(key, f"hits={hits / positives:.4%} exact={exact / cells:.4%} count={same_count / cells:.4%}",
              "changes", result[key].get("sets_changed_vs_beta0", "-"))
    save_json(root / "Run3-A_ranking.json", {
        "scope": "exploratory_true_count_diagnostic", "split": "val", "tiles": len(data),
        "code_commit": code_commit(), "screen_commit": report["code_commit"], "step": report["step"],
        "physical_gpu": report["screen_gpu"] if device.type == "cuda" else None,
        "k": [1, 2, 3], "columns": ["cells", "top_k_hits", "exact_sets", "correct_counts", "absolute_count_error"],
        "metrics": result,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--checkpoints", type=Path, default=CKPT_ROOT)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    diagnose(args.outputs, args.checkpoints, args.data_root, torch.device(args.device))
