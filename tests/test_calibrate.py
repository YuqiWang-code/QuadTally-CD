import pytest
import torch
from PIL import Image
from torch.nn import functional as F

from models.build import load_model
from models.data.normalization import NORMALIZATION
from models.data.split import levir_partition
from models.innovations import MarginCalibration
from models.model import build_model
from tools import calibrate


def test_fit_cache_keeps_full_cells_only_for_reachable_errors_and_hits():
    z = torch.tensor([[2., -1, -1, -1], [0., .5, -1, -1], [2.1, -1, -1, -1], [.6, 0, 0, 0]])
    z = z[:, :, None, None]
    y = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1], [1, 0, 1, 0.]])
    output = {"h": torch.zeros(4, 16, 1, 1), "u": z - 1, "z": z}
    cached = calibrate.active_cells(output, F.pixel_shuffle(y[:, :, None, None], 2).squeeze(1))
    assert cached.shape == (2, 28)
    torch.testing.assert_close(cached[:, 16:20], z[[0, 3], :, 0, 0] - 1)
    torch.testing.assert_close(cached[:, 24:], y[[0, 3]])


def test_strength_uses_global_f1_and_smallest_tied_value():
    target = torch.tensor([[[1., 0], [0, 0]]])
    layer = MarginCalibration()
    w = torch.zeros(17)
    w[16] = 1
    h = torch.zeros(1, 16, 1, 1)

    def batch(logits):
        return {"h": h, "z": torch.tensor(logits).view(1, 4, 1, 1)}, target

    first = batch([.25, -1, -1, -1])
    second = batch([3., .25, .25, .25])
    # Mean batch F1 prefers zero; pooling the TP, FP and FN favors 0.25.
    result = calibrate.select_strength([first, second], layer, w)
    assert result == pytest.approx({"strength": .25, "dev_f1": 2 / 3, "uncalibrated_dev_f1": 4 / 7})
    assert layer.projection.bias.item() == .25
    assert calibrate.select_strength([first], layer, w)["strength"] == 0.


def test_full_training_checkpoint_cannot_reuse_its_images_for_calibration(monkeypatch, tmp_path):
    ckpt = {"variant": "a5", "partition": "all", "dataset": "LEVIR-CD-256"}
    monkeypatch.setattr(calibrate, "load_model", lambda *args: (None, ckpt))
    with pytest.raises(ValueError, match="source80"):
        calibrate.calibrate(tmp_path / "a5.pth", tmp_path / "cal.pth", tmp_path, "cpu", 1)


def test_export_and_reload_from_only_fit_and_dev_images(tmp_path):
    root = tmp_path / "LEVIR-CD-256"
    for folder in ("list", "A", "B", "label"):
        (root / folder).mkdir(parents=True)
    names = [f"train_{i}_0.png" for i in range(10)]
    (root / "list/train.txt").write_text("\n".join(names), encoding="utf-8")
    parts = levir_partition(names)
    for split in ("fit", "dev"):
        name, = parts[split]
        for phase in ("A", "B"):
            Image.new("RGB", (32, 32)).save(root / phase / name)
        mask = torch.zeros(32, 32, dtype=torch.uint8)
        if split == "dev":
            mask[::2, ::2] = 255
        Image.fromarray(mask.numpy()).save(root / "label" / name)

    # A fixed four-position head predicts one high and three marginal scores.
    model = build_model("a5")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.position.bias.copy_(torch.tensor([1., .5, .5, .5]))
        model.backbone.head6[0].conv.weight[0, 4] = 1.
    src, dst = tmp_path / "a5.pth", tmp_path / "a5_17.pth"
    torch.save({"variant": "a5", "partition": "source80", "dataset": root.name,
                "normalization": NORMALIZATION[root.name], "model": model.state_dict()}, src)
    report = calibrate.calibrate(src, dst, tmp_path, "cpu", 1)
    restored, saved = load_model(dst)
    assert report == saved["calibration"] and report["dev_f1"] == 1.
    assert report["fit_cells"] == 256 and report["uncalibrated_dev_f1"] == .4
    x = torch.zeros(1, 3, 32, 32)
    assert torch.equal(restored(x, x)["logits"][0, 0] > 0, mask.bool())
