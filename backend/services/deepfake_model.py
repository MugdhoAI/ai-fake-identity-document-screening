"""Lazy Hugging Face ViT inference for a detected portrait region.

This adapter never turns a missing model into a synthetic 'AI' answer. Callers
receive a model result only when processor and checkpoint loaded successfully.
"""
from __future__ import annotations
from functools import lru_cache
import os
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
from backend.core.config import DEEPFAKE_MODEL_ID, HF_HOME

@lru_cache(maxsize=1)
def _load() -> tuple[Any, Any]:
    if not DEEPFAKE_MODEL_ID:
        raise RuntimeError("DEEPFAKE_MODEL_ID is not configured")
    os.environ.setdefault("HF_HOME", HF_HOME)
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    processor = AutoImageProcessor.from_pretrained(DEEPFAKE_MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(DEEPFAKE_MODEL_ID)
    model.to("cpu").eval()
    return processor, model

def is_manipulated_label(label: str) -> bool:
    value = label.casefold()
    return any(token in value for token in ("fake", "ai", "synthetic", "manipulated", "deepfake"))

def predict(face_bgr: np.ndarray) -> dict[str, Any]:
    """Return an actual ViT prediction or raise; caller owns fallback policy."""
    import torch
    processor, model = _load()
    rgb = face_bgr[:, :, ::-1]
    image = Image.fromarray(rgb)
    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits[0], dim=0).cpu().tolist()
    labels = {int(index): str(label) for index, label in model.config.id2label.items()}
    ranked = sorted(({"label": labels.get(i, str(i)), "probability": round(float(p), 4)} for i, p in enumerate(probabilities)), key=lambda item: item["probability"], reverse=True)
    manipulated = sum(item["probability"] for item in ranked if is_manipulated_label(item["label"]))
    prediction = "MANIPULATED / SYNTHETIC" if manipulated >= .5 else "REAL-LIKE"
    return {"mode": "AI MODEL", "model": DEEPFAKE_MODEL_ID, "prediction": prediction, "manipulation_probability_estimate": round(manipulated, 4), "class_probabilities": ranked, "note": "Vision Transformer estimate from the configured local/Hugging Face checkpoint. It is a screening signal, not proof of authenticity."}
