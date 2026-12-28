import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.innovations.quad import JointReadout
from models.innovations.run2a import FrozenReadout
from models.model import build_model
from tools.run2a_source_pairs import COUNTS
from tools.run2b_eval import evaluate_paths, measure_paths


@pytest.fixture
def paired_inputs():
    models = {arm: build_model(arm.split("_")[0]).eval()
              for arm in ("a0", "a1", "a2_on", "a5_on", "a2_off", "a5_off")}
    with torch.no_grad():
        for arm, model in models.items():
            head = getattr(model, "backbone", model).head6[0].conv
            head.weight.zero_()
            head.bias.zero_()
        # Position-only on predicts zeros, off predicts ones. Joint outputs reverse them.
        models["a5_on"].backbone.head6[0].conv.bias.fill_(-.5)
        models["a5_on"].count.bias[2] = 15
        models["a5_off"].backbone.head6[0].conv.bias.fill_(.5)
        models["a5_off"].count.bias[0] = 15
    y = torch.zeros(3, 32, 32)
    y[0, 0, 0] = 1
    y[1] = 1
    y[2, 0, :4] = 1
    y[2, 1, 0] = 1
    data = TensorDataset(*torch.rand(2, 3, 3, 32, 32), y)
    data.names = ["val_9_0.png", "val_1_0.png", "val_9_1.png"]
    return models, DataLoader(data, batch_size=2), torch.device("cpu"), .5


def test_paths_pair_by_loss_setting_and_source(paired_inputs):
    metrics, rows, paths = evaluate_paths(*paired_inputs)
    assert tuple(paths) == ("a0", "a1", "a2_on", "a5_on", "a5_beta0_on",
                            "a2_off", "a5_off", "a5_beta0_off")
    for arm, m in metrics.items():
        assert [sum(values) for values in zip(*rows[arm])] == [m[key] for key in COUNTS]
        assert m["mixed_cells"] == 3 and m["mixed_count_mae"] == 2
        assert sum(item["errors"] for item in m["by_k_vs_beta0"]) == m["fp"] + m["fn"]
        assert sum(m["pure_bg_fp_bands"]) == m["pure_bg_fp"]
        assert sum(m["pure_change_fn_bands"]) == m["pure_change_fn"]
        if arm.startswith(("a2", "a5_beta0")):
            assert isinstance(paths[arm], FrozenReadout)
            assert not any(isinstance(layer, JointReadout) for layer in paths[arm].modules())
    assert rows["a2_on"] == [[0, 0, 1024, 0, 0, 0, 0, 1024], [0, 0, 6, 0, 0, 6, 0, 0]]
    assert rows["a5_on"] == rows["a5_beta0_off"]
    assert rows["a5_off"] == rows["a5_beta0_on"]
    assert metrics["a5_on"]["pure_change_fn_bands"] == [0, 0, 0]
    assert metrics["a5_off"]["pure_change_fn_bands"] == [0, 0, 1024]
    for arm in ("a0", "a1", "a2_on", "a5_beta0_on", "a5_beta0_off"):
        assert all(item["broken"] == item["corrected"] == 0 for item in metrics[arm]["by_k_vs_beta0"])
    assert [row["net_corrected"] for row in metrics["a5_on"]["by_k_vs_beta0"]] == [-2036, -2, 0, 2, 1024]
    for arm in ("a5_off", "a2_off"):
        assert [row["net_corrected"] for row in metrics[arm]["by_k_vs_beta0"]] == [2036, 2, 0, -2, -1024]
    timing = measure_paths(paths, paired_inputs[2], {"size": 32, "warmup": 1, "runs": 2})
    assert timing.keys() == paths.keys()
    assert all(row["schedule"] == "interleaved" and row["passes"] == 1 for row in timing.values())
    for name in ("a2_on", "a2_off", "a5_beta0_on", "a5_beta0_off"):
        assert timing[name]["parameters"] == 593076
        assert timing[name]["conv_macs"] == timing["a2_on"]["conv_macs"]


@pytest.mark.parametrize("model,key,arm", [("a2_off", "logits", "a2_off"), ("a5_on", "u", "a5_beta0_on")])
def test_changed_position_logits_prevent_timing(paired_inputs, model, key, arm):
    def shift_pixel(module, inputs, output):
        output[key][0, 0, 0, 0] -= .01

    paired_inputs[0][model].register_forward_hook(shift_pixel)
    with pytest.raises(ValueError, match=arm):
        evaluate_paths(*paired_inputs)
