"""Single-view 256² pair inference cost in eager CPU mode, with an explicit FLOP convention."""

import argparse
from collections import Counter

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from models.model import build_model
from tools.run4a_probe import CONTEXT, DETAIL, branches


class InferenceCost(TorchDispatchMode):
    """Count floating arithmetic separately from comparisons and data movement."""

    def __init__(self):
        super().__init__()
        self.flops = Counter()
        self.comparisons = 0
        self.rearranged = Counter()
        self.unclassified = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        op = str(func).split(".")[1]
        out = result if torch.is_tensor(result) else result[0]
        n = out.numel()
        if op == "convolution":
            self.flops["conv"] += 2 * n * args[1][0].numel()
        elif op == "native_batch_norm":
            self.flops["bn"] += 2 * n
        elif op in ("silu", "gelu", "sigmoid", "tanh"):
            self.flops["activation"] += n * {"silu": 5, "gelu": 5, "sigmoid": 4, "tanh": 1}[op]
        elif op in ("mul", "add", "sub", "rsub", "neg", "abs", "div", "sqrt", "pow"):
            self.flops["elementwise"] += n
        elif op in ("mean", "sum", "linalg_vector_norm"):
            self.flops["reduction"] += {"mean": args[0].numel(), "sum": args[0].numel() - n,
                                        "linalg_vector_norm": 2 * args[0].numel()}[op]
        elif op == "upsample_bilinear2d":
            self.flops["bilinear"] += 7 * n
        elif op == "max_pool2d_with_indices":
            self.comparisons += n * (args[1][0] * args[1][1] - 1)
        elif op == "amax":
            self.comparisons += args[0].numel() - n
        elif op in ("gt", "ge", "clamp_min"):
            self.comparisons += n
        elif op in ("im2col", "pixel_shuffle", "pixel_unshuffle", "cat", "stack", "where"):
            self.rearranged[op] += n
        elif op not in ("unsqueeze", "view", "expand", "empty", "_to_copy", "masked_fill",
                        "bitwise_not", "new_ones", "split", "replication_pad2d", "slice", "squeeze", "select"):
            self.unclassified.add(str(func))
        return result


@torch.no_grad()
def measure():
    torch.set_num_threads(4)
    torch.manual_seed(36)
    baseline = build_model("a0").eval()
    parent = build_model("a2").eval()
    heads = branches(36, CONTEXT | DETAIL).eval()
    a, b = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
    e4, e5 = [], []
    for stage, collection in ((parent.backbone.encoder4[-1], e4), (parent.backbone.encoder5[-1], e5)):
        stage.register_forward_hook(lambda layer, inputs, out, dest=collection: dest.append(out))

    for name in ("A0", "P", *heads, "C+D", "Csb+Dn", "Cf+Df"):
        e4.clear()
        e5.clear()
        active = [] if name in ("A0", "P") else name.split("+")
        modules = [baseline if name == "A0" else parent, *(heads[k] for k in active)]
        params = sum(p.numel() for model in modules for p in model.parameters())
        with InferenceCost() as cost:
            if name == "A0":
                raw = baseline(a, b)[0]
            else:
                raw, h, _, e, _ = parent.position_features(a, b)
                if active:
                    z = u = F.pixel_unshuffle(raw, 2)
                    for k in active:
                        branch = heads[k]
                        shift = branch(e4, e5, u.shape[-2:], u) if k in CONTEXT else branch(e, h, u)
                        z = z + shift
                    raw = F.pixel_shuffle(z, 2)
            mask = raw.sigmoid() > 0.5
        print(name, params, "params", cost.flops["conv"] / 2e9, "conv GMAC",
              "estimated GFLOPs", sum(cost.flops.values()) / 1e9, list(mask.shape), dict(cost.flops))
        print("comparisons", cost.comparisons, "rearranged elements", dict(cost.rearranged))
        if cost.unclassified:
            print("unclassified operators", sorted(cost.unclassified))


@torch.no_grad()
def network_cost(arm, *, fixed=False, use_affinity=True, uniform=False):
    """CPU arithmetic estimate for one hard mask with training-only count enumeration removed."""
    from tools.run4a_scalar import neighbor_sum
    model = build_model(arm).eval()
    a, b = torch.zeros(2, 1, 3, 256, 256)
    params = sum(p.numel() for p in model.parameters())
    if not use_affinity:
        params -= model.propagation.project.weight.numel()
    with InferenceCost() as cost:
        raw = model(a, b)[0] if arm == "a0" else model.position_features(
            a, b, use_affinity=use_affinity, uniform=uniform)[0]
        if fixed:
            raw = raw + (.25 * neighbor_sum(raw)).tanh()
        mask = raw.sigmoid() > .5
    if cost.unclassified:
        raise ValueError(f"Uncounted inference operations: {sorted(cost.unclassified)}")
    return {"parameters": params, "conv_macs": cost.flops["conv"] // 2,
            "estimated_flops": sum(cost.flops.values()), "comparisons": cost.comparisons,
            "size": mask.size(-1), "passes": 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", action="store_true", help="Measure integrated Run4-A models")
    if parser.parse_args().network:
        from tools.run4a_plan import COMBOS, CONTROLS
        torch.set_num_threads(4)
        for key in CONTROLS + COMBOS:
            print(key, network_cost(key))
        print("a2_fixed", network_cost("a2", fixed=True))
    else:
        measure()
