"""Exercise the paired initialization and update each arm on a real training batch."""

import argparse
import io
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.data import ChangeDataset
from models.data.split import levir_partition
from models.engine import train_batch
from models.model import RUN4_VARIANTS, V1_VARIANTS, build_model
from models.resume import restore_rng, rng_state
from models.train import CKPT_ROOT, configure_seed


def run4a_steps(model, batch, device):
    """Exercise the initial gradient paths and replay update four from RAM."""
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=2e-4)
    model.train()
    layers = {"position": model.position, "strength": model.propagation.strength,
              "project": model.propagation.project, "context": model.context.out,
              "e3": model.context.fine.conv, "e4": model.context.skip.conv, "e5": model.context.deep[0].conv}
    first = {"position": 1, "strength": 1, "project": 2, "context": 2, "e3": 2, "e4": 2, "e5": 2}
    for step in range(1, 4):
        loss = train_batch(model, batch, optimizer, device, 5e-4, .01)
        grads = {k: float(layer.weight.grad.abs().mean()) for k, layer in layers.items()}
        for k, value in grads.items():
            if step >= first[k] and not 0 < value < float("inf"):
                raise ValueError(f"Inactive or non-finite {k} gradient at step {step}")
        print(json.dumps({"step": step, "loss": loss, "mean_abs_grad": grads}), flush=True)

    snapshot = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": rng_state(device)}, snapshot)
    expected = train_batch(model, batch, optimizer, device, 5e-4, .01)
    snapshot.seek(0)
    state = torch.load(snapshot, map_location="cpu", weights_only=True)
    resumed = build_model(model.variant).to(device)
    resumed.backbone.recompute_high_res = True
    resumed.load_state_dict(state["model"])
    optimizer = torch.optim.AdamW(resumed.parameters())
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"], device)
    actual = train_batch(resumed, batch, optimizer, device, 5e-4, .01)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(resumed.state_dict(), model.state_dict(), rtol=0, atol=0)
    print(json.dumps({"step": 4, "loss": actual, "resume_matches": True}), flush=True)


def run4a(data, pretrained, device):
    batch = tuple(x.to(device) for x in next(iter(DataLoader(data, batch_size=2))))
    source = torch.load(pretrained, map_location="cpu", weights_only=True)["state_dict"]
    shared = {}
    for variant in ("a0", "a2", *RUN4_VARIANTS):
        configure_seed(36, True)
        model = build_model(variant, pretrained, paired_init=True)
        trunk = getattr(model, "backbone", model)
        trunk.recompute_high_res = True
        state = trunk.state_dict()
        if variant == "a0":
            reference = state
        for k, value in state.items():
            expected = reference[k] if ".diff." in k else source[k]
            torch.testing.assert_close(value, expected, rtol=0, atol=0, msg=k)
        encoder = sum(k.startswith(("conv_1.", "encoder")) for k in state)
        if variant != "a0":
            for k, value in model.state_dict().items():
                if k.startswith("backbone."):
                    continue
                if k not in shared:
                    shared[k] = value.clone()
                torch.testing.assert_close(value, shared[k], rtol=0, atol=0, msg=k)
        model.to(device).eval()
        with torch.no_grad():
            output = model(*batch[:2])
            if variant == "a2":
                baseline = output
            elif variant in RUN4_VARIANTS:
                for k in ("e", "d", "maps", "u", "logits", "logq"):
                    torch.testing.assert_close(output[k], baseline[k], rtol=0, atol=0, msg=variant + " " + k)
        print(json.dumps({"variant": variant, **model.initialization, "encoder_matched": encoder,
                          "paired": True}), flush=True)
        if variant == "a2_c3d":
            run4a_steps(model, batch, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/share_datasets/CD"))
    parser.add_argument("--pretrained", type=Path, default=CKPT_ROOT / "pretrained/schanger_small_pretrain.pth")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--run4a", action="store_true", help="Run4-A initial states, gradients and in-memory replay")
    args = parser.parse_args()
    torch.set_num_threads(1)
    configure_seed(36, True)
    data = ChangeDataset(args.data_root, "LEVIR", "train")
    if args.run4a:
        run4a(data, args.pretrained, torch.device(args.device))
        return
    parts = levir_partition(data.names)
    print("Training tiles:", {key: len(value) for key, value in parts.items()})
    data.names = parts["main"]
    batch = next(iter(DataLoader(data, batch_size=2)))
    for variant in V1_VARIANTS:
        configure_seed(36, True)
        model = build_model(variant, args.pretrained, paired_init=True)
        trunk = getattr(model, "backbone", model)
        if variant == "a0":
            initial = {k: v.clone() for k, v in model.state_dict().items()}
        for key, value in trunk.state_dict().items():
            expected = initial[key]
            if variant == "a1" and key == "head6.0.conv.weight":
                expected = expected[:, :4]
            torch.testing.assert_close(value, expected, rtol=0, atol=0, msg=key)
        model.to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), weight_decay=2e-4)
        loss = train_batch(model, batch, optimizer, args.device, 5e-4, 0.1)
        print(json.dumps({"variant": variant, **model.initialization, "loss": loss}), flush=True)


if __name__ == "__main__":
    main()
