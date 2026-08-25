import torch
import numpy as np
import pytest
from backend.services import deepfake_model

class _Processor:
    def __call__(self, images, return_tensors):
        assert return_tensors == "pt"
        return {}

class _Model:
    class config:
        id2label = {0: "REAL", 1: "FAKE"}
    def __call__(self, **kwargs):
        return type("Output", (), {"logits": torch.tensor([[0.0, 2.0]])})()

def test_predict_uses_model_logits(monkeypatch):
    monkeypatch.setattr(deepfake_model, "_load", lambda: (_Processor(), _Model()))
    result = deepfake_model.predict(np.zeros((32, 32, 3), dtype=np.uint8))
    assert result["mode"] == "AI MODEL"
    assert result["prediction"] == "MANIPULATED / SYNTHETIC"
    assert result["manipulation_probability_estimate"] > .5

def test_predict_surfaces_loader_failure(monkeypatch):
    def unavailable(): raise RuntimeError("checkpoint unavailable")
    monkeypatch.setattr(deepfake_model, "_load", unavailable)
    with pytest.raises(RuntimeError, match="checkpoint unavailable"):
        deepfake_model.predict(np.zeros((32, 32, 3), dtype=np.uint8))
