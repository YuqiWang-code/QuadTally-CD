"""Read Run3-C validation counts and size the proposed branches on synthetic CPU tensors."""

import json
from pathlib import Path

import torch
from torch import nn

from models.complexity import complexity
from models.innovations.run4a import BoundaryDetail, CellContext
from models.quad_tally_cd import QuadTallyCD

REPORT = Path(__file__).resolve().parents[1] / "outputs/v1_quadtally/Run3-C_screen_report.json"


def decompose(metrics):
    print("path       pure_reversed  pure_partial   mixed   total   reversed/total")
    for key in ("a0", "a1", "a2_off", "low_b0", "mid_b0", "a2_on", "low_b1", "mid_b1"):
        row = metrics[key]
        matrix = row["count_confusion"]
        full = 4 * (matrix[0][4] + matrix[4][0])
        partial = sum(k * matrix[0][k] + (4 - k) * matrix[4][k] for k in (1, 2, 3))
        mixed = row["mixed_fp"] + row["mixed_fn"]
        total = row["fp"] + row["fn"]
        assert full + partial + mixed == total
        print(f"{key:10} {full:12} {partial:13} {mixed:8} {total:7} {full/total:10.2%}")

    for level in ("low", "mid"):
        base, edited = metrics[level + "_b0"], metrics[level + "_b1"]
        changes = edited["by_k_vs_" + level + "_b0"]
        print(f"{level}  break-even add/remove {base['f1']/2:.3%} / {1-base['f1']/2:.3%}")
        for label, rows in (("actual", changes), ("oracle mixed only", changes[1:4])):
            add, false_add, remove, false_remove = (
                sum(r[key] for r in rows)
                for key in ("corrected_add", "broken_add", "corrected_remove", "broken_remove")
            )
            tp = base["tp"] + add - false_remove
            fp = base["fp"] + false_add - remove
            fn = base["fn"] - add + false_remove
            if rows is changes:
                assert (tp, fp, fn) == (edited["tp"], edited["fp"], edited["fn"])
            print(f"  {label}: add {add/(add+false_add):.3%}, remove {remove/(remove+false_remove):.3%}, "
                  f"global F1 {2*tp/(2*tp+fp+fn):.4%}")


def probe():
    """Use the existing A2 forward pass without changing its training or evaluation entry points."""
    torch.manual_seed(36)
    torch.set_num_threads(4)
    model = QuadTallyCD("a2").eval()
    stats = complexity(model)
    # The shared backbone applies the individual blocks alternately to both dates.
    stages = (model.backbone.encoder4[-1], model.backbone.encoder5[-1])
    pairs = {stage: [] for stage in stages}
    hooks = [stage.register_forward_hook(lambda layer, inputs, out: pairs[layer].append(out))
             for stage in stages]
    with torch.no_grad():
        result = model(torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256))
    for hook in hooks:
        hook.remove()
    u = result["u"]
    context = CellContext().eval()
    detail = BoundaryDetail().eval()
    inputs = {"C": (context, (pairs[stages[0]], pairs[stages[1]], u.shape[-2:])),
              "D": (detail, (result["e"], result["h"], u))}
    params, macs = stats["parameters"], stats["conv_macs"]
    print(f"A2  {params:,} parameters  {macs:,} convolution MACs")

    def record(conv, args, output):
        nonlocal macs
        macs += output.numel() * conv.weight[0].numel()

    for name, (branch, args) in inputs.items():
        hooks = [m.register_forward_hook(record) for m in branch.modules() if isinstance(m, nn.Conv2d)]
        before = macs
        shift = branch(*args)
        for hook in hooks:
            hook.remove()
        assert torch.equal(u + shift, u)
        (shift * torch.randn_like(shift)).sum().backward()
        grad = branch.out.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        count = sum(p.numel() for p in branch.parameters())
        params += count
        print(f"{name}  +{count:,} parameters  +{macs-before:,} convolution MACs")
    print(f"A2+C+D  {params:,} parameters  {macs:,} convolution MACs")

    # Check the two intended constraints with nonzero residuals.
    with torch.no_grad():
        for branch in (context, detail):
            nn.init.normal_(branch.out.weight, std=0.05)
        e4, e5, size = inputs["C"][1]
        g = context(e4, e5, size)
        d = detail(*inputs["D"][1])
        assert g.abs().sum() > 0 and d.abs().sum() > 0
        torch.testing.assert_close(g, context(e4[::-1], e5[::-1], size))
        torch.testing.assert_close((u + g + d).mean(1, keepdim=True), u.mean(1, keepdim=True) + g)
        print("Zero start, readout gradients, context symmetry and cell mean: OK")


if __name__ == "__main__":
    decompose(json.loads(REPORT.read_text(encoding="utf-8"))["metrics"])
    probe()
