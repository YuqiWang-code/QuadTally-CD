from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.model import build_model
from tools.run4a_eval import evaluate_paths
from tools.run4b0_plan import ARMS
from tools.screen_run4b0 import CalibrationPairs, check_configs, recalibrate
from tools.screen_run4a import check_replay


def test_train_only_selection_ignores_input_order():
    names = [f"train_{i}_{j}.png" for i in range(5) for j in range(16)]
    config = {"sources": 5, "seed": 36}
    chosen = CalibrationPairs(SimpleNamespace(names=names), config)
    assert chosen.names == CalibrationPairs(SimpleNamespace(names=names[::-1]), config).names
    assert len({n.rsplit("_", 1)[0] for n in chosen.names}) == len(chosen) == 5
    with pytest.raises(ValueError):
        CalibrationPairs(SimpleNamespace(names=names[1:]), config)


def test_calibration_and_replay_cover_locked_arms():
    models = {k: build_model(k).eval() for k in ARMS}
    a, b = torch.randn(2, 2, 3, 32, 32)
    device = torch.device("cpu")
    copies = recalibrate(models, [(a, b)], device, 13)
    for k, model in models.items():
        buffers = dict(copies[k].named_buffers())
        changed = [name for name, value in model.named_buffers() if not torch.equal(value, buffers[name])]
        assert sum(name.endswith("num_batches_tracked") for name in changed) == 13
        assert all(name.removeprefix("backbone.").startswith(("conv_1.", "encoder1.", "encoder2."))
                   for name in changed)
        assert all(not layer.training for layer in copies[k].modules())
        assert all(torch.equal(x, y) for x, y in zip(model.parameters(), copies[k].parameters()))
    dataset = TensorDataset(a, b, (a[:, 0] > 0).float())
    dataset.names = ["val_0_0.png", "val_1_0.png"]
    scores, rows = evaluate_paths(models, DataLoader(dataset, batch_size=2), device,
                                  "a2_c3", calibrated=copies)
    assert len(scores) == 22 and {arm + "_bn" for arm in ARMS} <= scores.keys()
    assert check_replay({}, scores, rows)["passed"]


def test_transfer_must_match_original():
    originals = {"a2_c3": dict(initialization={}, pretrained_scope={}, workers=4, training_pairs=7120,
                               validation_pairs=1024, pretrained="schanger_small_pretrain.pth",
                               recompute_high_res=True, device="cuda", physical_gpu=0,
                               normalization={"A": {"means": [.5, .5, .5]}})}
    configs = deepcopy(originals)
    check_configs(configs, originals)
    configs["a2_c3"]["normalization"]["A"]["means"][1] = 0.
    with pytest.raises(ValueError, match="a2_c3"):
        check_configs(configs, originals)
