import pytest
import torch
from torch.nn import functional as F

from models.backbones import SChangerSmall
from models.innovations.run4_network import BoundaryPropagation, SemanticContext
from models.losses import change_loss
from models.model import RUN4_VARIANTS, build_model


@pytest.fixture(scope="module", autouse=True)
def deterministic_batches():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(threads)


def test_paired_backbone_branches_and_training_output(tmp_path):
    torch.manual_seed(36)
    path = tmp_path / "single_date.pth"
    source = {k: v for k, v in SChangerSmall().state_dict().items() if ".diff." not in k}
    torch.save({"state_dict": source}, path)
    a, b = torch.randn(2, 2, 3, 32, 48)
    shared = {}
    with torch.no_grad():
        for name in ("a2", *RUN4_VARIANTS):
            torch.manual_seed(36)
            net = build_model(name, path, paired_init=True).train()
            assert net.count is None and net.initialization == {"loaded_keys": 524, "loaded_params": 566224}
            assert torch.equal(net.backbone.conv_1.conv.weight, source["conv_1.conv.weight"])
            for key, tensor in net.state_dict().items():
                if key not in shared:
                    shared[key] = tensor.clone()
                assert torch.equal(shared[key], tensor), (name, key)
            output = net(a, b)
            if name == "a2":
                baseline, after = output, torch.get_rng_state()
            else:
                assert torch.equal(after, torch.get_rng_state())
                for key in ("logits", "e", "d", "u", "logq"):
                    assert torch.equal(output[key], baseline[key]), (name, key)
                torch.testing.assert_close(output["maps"], baseline["maps"], rtol=0, atol=0)
                assert torch.equal(output["h"], baseline["h"]) == (net.context is None)


def test_context_distinguishes_modulation_from_addition():
    torch.manual_seed(36)
    h = torch.randn(2, 16, 16, 24)
    scales = [torch.randn(2, 2, c, 8//s, 12//s).unbind() for c, s in ((40, 1), (48, 2), (48, 4))]
    add = SemanticContext("c1").eval()
    mod = SemanticContext("c2").eval()
    torch.nn.init.normal_(add.out.weight, std=.1)
    mod.load_state_dict(add.state_dict())
    field = add(torch.zeros_like(h), *scales)
    assert field.abs().sum() > 0
    torch.testing.assert_close(add(h, *scales), h + field)
    assert field.abs().max() <= .5
    torch.testing.assert_close(mod(h, *scales), h * (1 + field))
    torch.testing.assert_close(mod(h, *scales), mod(h, *(pair[::-1] for pair in scales)))
    fine = SemanticContext("c3").eval()
    fine.load_state_dict(mod.state_dict(), strict=False)
    assert not torch.equal(fine(h, *scales), fine(h, (scales[0][0],) * 2, *scales[1:]))
    torch.nn.init.zeros_(fine.fine.conv.weight)
    assert torch.equal(fine(h, *scales), mod(h, *scales))


@pytest.mark.parametrize("variant", ["a0", "a2_c3d"])
def test_recompute_matches_update_batchnorm_and_rng(variant):
    import copy
    torch.manual_seed(36)
    reference = build_model(variant).train()
    recomputed = copy.deepcopy(reference)
    getattr(recomputed, "backbone", recomputed).recompute_high_res = True
    a, b = torch.randn(2, 2, 3, 32, 48)
    y = torch.randint(0, 2, (2, 32, 48)).float()

    def step(model):
        from models.model import predict
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0005)
        torch.manual_seed(73)
        output = predict(model, a, b)
        loss = change_loss(output, y, mixed_weight=.01)
        loss.backward()
        optimizer.step()
        return (loss.detach(), torch.get_rng_state(), model.state_dict(),
                {key: p.grad for key, p in model.named_parameters()})

    torch.testing.assert_close(step(recomputed), step(reference), rtol=0, atol=0)


def test_propagation_weights_and_replicated_edges():
    torch.manual_seed(42)
    d = BoundaryPropagation()
    a, b = torch.randn(2, 2, 16, 5, 7)
    raw = torch.randn(2, 1, 5, 7)
    p = raw.sigmoid()
    assert torch.equal(d(a, b, raw), raw)
    d.weights(a, b, p, use_affinity=False).sum().backward()
    # 8 neighbors with a 0.25 right derivative at each pixel.
    assert d.strength.bias.grad.item() == 2 * p.numel()
    with torch.no_grad():
        d.strength.bias.fill_(.7)
        w = d.weights(a, b, p)
        assert w.min() >= 0 and w.max() <= .25
        torch.testing.assert_close(w, d.weights(b, a, p))
        torch.testing.assert_close(w[:, 4, :, :-1], w[:, 3, :, 1:])
        torch.testing.assert_close(w[:, 7, :-1, :-1], w[:, 0, 1:, 1:])
        assert torch.equal(d(a, b, torch.ones_like(raw)), torch.ones_like(raw))
        neighbors = F.unfold(F.pad(p, (1, 1, 1, 1), mode="replicate"), 3).view(2, 9, 5, 7)
        fixed = raw + (.25 * d.strength.bias.tanh() * (neighbors - p).sum(1, keepdim=True)).tanh()
        torch.testing.assert_close(d(a, b, raw, use_affinity=False), fixed)
        assert not torch.equal(d(a, b, raw), fixed)
        uniform = raw + (w.mean(1, keepdim=True) * (neighbors - p).sum(1, keepdim=True)).tanh()
        torch.testing.assert_close(d(a, b, raw, uniform=True), uniform)
        assert not torch.equal(d(a, b, raw), uniform)


def test_combined_loss_trains_both_branches_and_readout_replays():
    torch.manual_seed(73)
    net = build_model("a2_c3d").train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    a, b = torch.randn(2, 2, 3, 32, 48)
    y = torch.randint(0, 2, (2, 32, 48)).float()
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        change_loss(net(a, b), y, mixed_weight=.01).backward()
        active = [net.position, net.propagation.strength]
        if step >= 1:
            active.extend((net.context.out, net.propagation.project))
            active.extend((net.context.skip.conv, net.context.fine.conv, net.context.deep[0].conv))
        for layer in active:
            g = layer.weight.grad
            assert torch.isfinite(g).all() and g.abs().sum() > 0, (step, layer)
        optimizer.step()

    net.eval()
    with torch.no_grad():
        calls = []
        hook = net.backbone.encoder4[-1].register_forward_hook(lambda *args: calls.append(1))
        out = net(a, b)
        hook.remove()
        assert len(calls) == 2
        raw, h, maps, *_ = net.position_features(a, b)
        assert torch.equal(raw, out["logits"])
        assert torch.equal(h, out["h"])
        u = F.pixel_unshuffle(raw, 2)
        assert torch.equal(u, out["u"]) and torch.equal(u, out["z"])
        assert torch.equal(net.readout(u)[1], out["logq"])
        no_detail = net.position_features(a, b, use_detail=False)[0]
        assert torch.equal(net.backbone.head6(torch.cat(maps, 1)), no_detail)
        assert not torch.equal(raw, no_detail)
        assert not torch.equal(raw, net.position_features(a, b, use_context=False)[0])
        assert not torch.equal(raw, net.position_features(a, b, use_affinity=False)[0])
        parent = build_model("a2").eval()
        parent.load_state_dict({k: net.state_dict()[k] for k in parent.state_dict()})
        stripped = net.position_features(a, b, use_context=False, use_detail=False)[0]
        assert torch.equal(stripped, parent(a, b)["logits"])
