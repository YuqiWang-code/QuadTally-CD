import json

from PIL import Image
import pytest
import torch
from torch.nn import functional as F

from models.data.normalization import NORMALIZATION
from models.data.split import levir_partition
from models.innovations.quad import JointReadout
from models.innovations.run2a import cell_gate
from models.model import build_model
from tools.benchmark import inference_path
from tools.run2a_readouts import _fit_gate, _select_strengths, fit_readouts, load_readouts


SETTINGS = {"strengths": [0, .25, .5, 1], "gate_l2": .001, "gate_max_iter": 20}


@torch.inference_mode()
def test_direct_path_matches_positions_and_skips_count_head():
    model = build_model("a5").eval()
    model.count.bias.copy_(torch.tensor([-.8, 1.2, .5]))
    a, b = torch.randn(2, 1, 3, 32, 32)
    reference = model(a, b)
    weights = [0.] * 17
    weights[1] = .4
    options = {"a5_lambda": {"strength": .25}, "a5_gate": {"strength": 1.}, "gate_weights": weights}
    paths = load_readouts(model, options)
    direct = paths["a5_beta0"]
    assert not hasattr(direct, "count")
    assert not any(isinstance(module, JointReadout) for module in direct.modules())
    stats, forward = inference_path(direct, "single", 32, None)
    assert stats["parameters"] == 593076
    assert torch.equal(forward(a, b), F.pixel_shuffle(reference["u"], 2).sigmoid())
    gate = (.4 * reference["h"][:, 1:2]).sigmoid()
    for name, factor in (("a5_lambda", .25), ("a5_gate", gate)):
        expected = reference["u"] + factor * (reference["z"] - reference["u"])
        torch.testing.assert_close(paths[name](a, b)["logits"], F.pixel_shuffle(expected, 2))
    assert model.count is not None and not model.training


def test_dev_strength_uses_pooled_f1_and_prefers_smallest_tie():
    y = torch.tensor([[[1., 0.], [0., 0.]]])

    def pair(u, z):
        return ({"h": torch.zeros(1, 16, 1, 1), "u": torch.tensor(u).view(1, 4, 1, 1),
                 "z": torch.tensor(z).view(1, 4, 1, 1)}, y)

    first = pair([.25, -1, -1, -1], [-.75, -1, -1, -1])
    second = pair([3., .25, .25, .25], [3., -.75, -.75, -.75])
    selection = _select_strengths([first, second], cell_gate([0.] * 17), [1, 0, .5, .25])
    assert selection["a5_lambda"] == {"strength": .25, "dev_f1": 2 / 3}
    assert selection["a5_gate"] == {"strength": .5, "dev_f1": 2 / 3}
    assert selection["dev_grid"][0]["a5_gate"] == 4 / 7


def test_gate_balances_rare_cells_and_uses_frozen_features():
    features = torch.zeros(100, 16, dtype=torch.float64)
    labels = torch.zeros(100, dtype=torch.float64)
    with pytest.raises(ValueError, match="pure and mixed"):
        _fit_gate(features, labels, SETTINGS)
    labels[0] = 1
    features[:, 0] = 2 * labels - 1
    w, n = _fit_gate(features, labels, SETTINGS)
    assert n == 1 and w[0] > 1 and abs(w[-1]) < 1e-5


@torch.inference_mode()
def test_readouts_fit_only_held_out_sources_and_round_trip(tmp_path):
    root = tmp_path / "LEVIR-CD-256"
    for directory in ("list", "A", "B", "label"):
        (root / directory).mkdir(parents=True)
    names = [f"train_{i}_0.png" for i in range(10)]
    (root / "list/train.txt").write_text("\n".join(names))
    parts = levir_partition(names)
    for split in ("fit", "dev"):
        name, = parts[split]
        for phase in ("A", "B"):
            Image.new("RGB", (32, 32)).save(root / phase / name)
        mask = Image.new("L", (32, 32))
        mask.putpixel((3, 3), 255)
        mask.save(root / "label" / name)
    model = build_model("a5").eval()
    model.backbone.head6[0].conv.weight.zero_()
    paths, metadata = fit_readouts(model, tmp_path, NORMALIZATION[root.name], SETTINGS, "cpu", 1)
    assert metadata["fit_images"] == metadata["dev_images"] == 1
    assert metadata["fit_cells"] == 256 and metadata["fit_mixed_cells"] == 1
    assert len(metadata["gate_weights"]) == 17
    assert all(metadata[arm]["strength"] == 0 for arm in ("a5_gate", "a5_lambda"))
    restored = load_readouts(model, json.loads(json.dumps(metadata, allow_nan=False)))
    a, b = torch.randn(2, 1, 3, 32, 32)
    for name, path in paths.items():
        assert not path.training and all(not p.requires_grad for p in path.parameters())
        assert torch.equal(path(a, b)["logits"], restored[name](a, b)["logits"])
