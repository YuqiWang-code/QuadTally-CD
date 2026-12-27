import pytest
import torch

from models.backbones import SChangerSmall


@pytest.fixture(scope="module", autouse=True)
def small_cpu_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_sharing_through_fourth_decoder_stage():
    full = SChangerSmall().eval()
    assert sum(p.numel() for p in full.parameters()) == 607_305
    a, b = torch.randn(2, 3, 32, 48), torch.randn(2, 3, 32, 48)
    with torch.no_grad():
        logits, maps = full(a, b)
        assert len(maps) == 5
        assert all(m.shape == (2, 1, 32, 48) for m in maps)
        torch.testing.assert_close(logits, full.head6(torch.cat(maps, dim=1)))
        trunk = SChangerSmall(full_resolution=False).eval()
        weights = full.state_dict()
        trunk.load_state_dict({k: weights[k] for k in trunk.state_dict()})
        e1, e2, d1, d2, earlier = trunk.forward_features(a, b)
        assert e1.shape == e2.shape == (2, 16, 32, 48)
        assert d1.shape == d2.shape == (2, 16, 16, 24)
        torch.testing.assert_close(earlier, maps[:4])


def test_iaild_transfer_and_four_input_fusion(tmp_path):
    path = tmp_path / "pretrain.pth"
    model = SChangerSmall()
    state = {k: v for k, v in model.state_dict().items() if ".diff." not in k}
    torch.save({"state_dict": state}, path)
    assert model.load_pretrained(path) == {"loaded_keys": 598, "loaded_params": 580_849}
    trunk = SChangerSmall(full_resolution=False)
    assert trunk.load_pretrained(path) == {"loaded_keys": 524, "loaded_params": 566_224}
    a1 = SChangerSmall(full_resolution=False, fusion_channels=4)
    assert a1.load_pretrained(path)["loaded_params"] == 566_223
    inputs = torch.randn(2, 4, 16, 16)
    padded = torch.cat((inputs, torch.zeros_like(inputs[:, :1])), dim=1)
    torch.testing.assert_close(a1.head6(inputs), model.head6(padded))


def test_a1_backpropagates_to_shared_encoder():
    model = SChangerSmall(full_resolution=False, fusion_channels=4)
    a, b = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
    logits, maps = model(a, b)
    assert len(maps) == 4
    logits.square().mean().backward()
    grad = model.conv_1.conv.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_detection_checkpoint_is_not_iaild_initialization(tmp_path):
    path = tmp_path / "detection.pth"
    model = SChangerSmall()
    torch.save({"state_dict": model.state_dict()}, path)
    with pytest.raises(ValueError, match="paired detection weights"):
        model.load_pretrained(path)
