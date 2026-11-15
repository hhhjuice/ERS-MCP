"""The original tiny pruning priors belong to the central weight deployment."""
import importlib

import pytest
import torch

from sgg_tool.runtime import _bootstrap_engine_path


@pytest.mark.parametrize("kind", ["HBB", "OBB"])
def test_pruning_prior_loads_original_values_from_central_weights(tmp_path, monkeypatch, kind):
    _bootstrap_engine_path()
    from maskrcnn_benchmark.modeling.roi_heads.relation_head.Autoencodermodel import Autoencoder1, Autoencoder2

    first = Autoencoder1(103, 25, 50, 50)
    second = Autoencoder2(103, 25, 50, 50)
    first_state = {key: torch.full_like(value, 0.25) for key, value in first.state_dict().items()}
    second_state = {key: torch.full_like(value, 0.75) for key, value in second.state_dict().items()}
    weights = tmp_path / "RS-Weights/SGGToolkit"
    weights.mkdir(parents=True)
    torch.save({"model_state_dict1": first_state, "model_state_dict2": second_state},
               weights / f"best_model_{kind}.pth")
    monkeypatch.setenv("RS_BENCHMARK_ROOT", str(tmp_path))
    from maskrcnn_benchmark.config import cfg
    monkeypatch.setattr(cfg, "OUTPUT_DIR", str(weights))
    # This is a path/loading regression; actual CUDA is tested by the MCP run.
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda module: module)
    module_name = "PPG_HBB" if kind == "HBB" else "PPG"
    module = importlib.import_module("maskrcnn_benchmark.modeling.roi_heads.relation_head." + module_name)
    predictor = getattr(module, module_name)()
    for name, value in predictor.model1.state_dict().items():
        assert torch.equal(value, first_state[name])
    for name, value in predictor.model2.state_dict().items():
        assert torch.equal(value, second_state[name])
