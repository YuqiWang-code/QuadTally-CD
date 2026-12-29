import torch
from torch.nn import functional as F

from tools.run4a_edits import edit_counts


def test_pure_transitions_and_tile_local_distance():
    # A vertical edge between columns 3 and 4. Only columns 2 through 5
    # have an opposite label within two pixels.
    target = torch.zeros(1, 2, 8)
    target[:, :, 4:] = 1
    u = torch.ones(1, 4, 1, 4)
    u[..., 1] = -1
    z = -u
    z[:, :2, :, 2] = 1
    counts = edit_counts(u, z, target)
    assert counts["corrected"] == counts["corrected_remove"] == 4
    assert counts["broken"] == 10
    assert counts["broken_add"] == 4 and counts["broken_remove"] == 6
    assert counts["whole_to_correct_cells"] == 1
    assert counts["correct_to_whole_cells"] == 2
    assert counts["whole_errors"] == 8
    assert counts["partial_errors"] == 2
    assert counts["pure_band_1_2_errors"] == 6
    assert counts["mixed_errors"] == counts["rank_at_u_swaps"] == counts["rank_at_z_swaps"] == 0
    assert all(x.ndim == 0 and x.dtype == torch.int64 and x.device == u.device for x in counts.values())


def test_ranking_replay_uses_predicted_counts_and_stable_ties():
    # u chooses position 1. With the same count z chooses position 0 on a tie.
    # Both rankings give the same set for z's count of three. Reverse on tile 2.
    u = torch.tensor([[0., 1., 0., -1.], [1., 1., 1., -1.]])[:, :, None, None]
    z = u.flip(0)
    target = torch.tensor([[[1., 0.], [1., 0.]]]).repeat(2, 1, 1)
    counts = edit_counts(u, z, target)
    assert counts["rank_at_u_swaps"] == counts["rank_at_z_swaps"] == 1
    assert counts["rank_at_u_net_tp"] == 1 and counts["rank_at_z_net_tp"] == -1
    assert counts["whole_errors"] == counts["partial_errors"] == counts["pure_band_1_2_errors"] == 0
    assert counts["mixed_errors"] == 4


def test_replay_matches_stable_sort_and_counts_add_across_batches():
    rng = torch.Generator().manual_seed(36)
    u, z = torch.randint(-2, 3, (2, 3, 4, 5, 7), generator=rng).float()
    target = torch.randint(0, 2, (3, 10, 14), generator=rng).float()
    truth = F.pixel_unshuffle(target[:, None], 2).bool()
    mixed = truth.any(1, keepdim=True) & ~truth.all(1, keepdim=True)
    counts = edit_counts(u, z, target)
    for label, scores in (("u", u), ("z", z)):
        k = (scores.sigmoid() > .5).sum(1, keepdim=True)
        old, new = [x.argsort(dim=1, descending=True, stable=True).argsort(1) < k for x in (u, z)]
        key = f"rank_at_{label}_"
        assert counts[key + "swaps"] == (new & ~old & mixed).sum()
        assert counts[key + "gained_tp"] == (new & ~old & mixed & truth).sum()
        assert counts[key + "lost_tp"] == (old & ~new & mixed & truth).sum()
        assert counts[key + "net_tp"] == (new & truth).sum() - (old & truth).sum()
    pieces = [edit_counts(*part) for part in zip(u.split(1), z.split(1), target.split(1))]
    for key in counts:
        assert counts[key] == sum(part[key] for part in pieces)
