import torch

from models.innovations.run4a import BoundaryDetail, CellContext, paired_evidence


def test_context_outputs_and_shared_initialization():
    torch.manual_seed(36)
    e4, e5 = [torch.randn(2, 2, 48, n, n).unbind() for n in (4, 2)]
    u = torch.randn(2, 4, 16, 16)
    torch.testing.assert_close(paired_evidence(*e4)[:, :-1], paired_evidence(*e4, match=False)[:, :-1])
    for mode in ("match", "colocated", "phase", "feedback"):
        torch.manual_seed(36)
        branch = CellContext(mode).eval()
        if mode == "match":
            shared = branch.fuse.state_dict()
        torch.testing.assert_close(branch.fuse.state_dict(), shared)
        g = branch(e4, e5, u.shape[-2:], u)
        assert g.shape == (2, 1, 16, 16) and torch.count_nonzero(g) == 0
        g.square().add(g).sum().backward()
        assert branch.out.weight.grad.abs().sum() > 0
        torch.nn.init.normal_(branch.out.weight)
        corrected = branch(e4, e5, u.shape[-2:], u)
        torch.testing.assert_close(corrected, branch(e4[::-1], e5[::-1], u.shape[-2:], u))
        shifted = branch(e4, e5, u.shape[-2:], u + 2)
        assert torch.equal(corrected, shifted) == (mode != "feedback")


def test_detail_range_and_centering_are_independent():
    torch.manual_seed(36)
    e, h = torch.randn(2, 16, 32, 32), torch.randn(2, 16, 16, 16)
    u = torch.randn(2, 4, 16, 16)
    template = BoundaryDetail()
    torch.nn.init.normal_(template.out.weight)
    results = {}
    for mode in ("free", "range", "centered", "range_centered"):
        branch = BoundaryDetail(mode).eval()
        branch.load_state_dict(template.state_dict())
        results[mode] = branch(e, h, u)
        flat = branch(e, h, torch.zeros_like(u))
        assert (torch.count_nonzero(flat) == 0).item() == mode.startswith("range")
    for mode, centered in (("free", "centered"), ("range", "range_centered")):
        x = results[mode]
        torch.testing.assert_close(results[centered], x - x.mean(1, keepdim=True))
