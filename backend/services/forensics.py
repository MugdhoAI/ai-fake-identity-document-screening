from __future__ import annotations
import logging

import cv2
import numpy as np

from backend.core.errors import ErrorCode, log_failure, public_message
from backend.services.deepfake_model import predict

logger = logging.getLogger(__name__)

def analyze_tampering(image: np.ndarray) -> tuple[dict, np.ndarray]:
    """ELA-style compression signal, clearly labelled as a demo heuristic."""
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else image
    diff = cv2.absdiff(image, recompressed)
    energy = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    normalized = cv2.normalize(energy, None, 0, 255, cv2.NORM_MINMAX)
    heat = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, .62, heat, .38, 0)
    estimate = round(min(0.85, float(np.mean(energy)) / 18), 2)
    prediction = "TAMPERED" if estimate >= 0.35 else "REAL"
    region = {"label": "Compression-inconsistency signal", "x": 0, "y": 0, "width": image.shape[1], "height": image.shape[0], "strength": estimate}
    return {
        "status": "CHECKED",
        "prediction": prediction,
        "mode": "DEMO HEURISTIC",
        "tamper_probability_estimate": estimate,
        "tamper_probability": estimate,
        "suspicious_regions": [region],
        "note": "Compression differences are a screening cue, not proof of manipulation."
    }, overlay

def analyze_face(image: np.ndarray) -> dict:
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        return {"mode": "DEMO HEURISTIC", "prediction": "FACE DETECTOR UNAVAILABLE", "manipulation_probability_estimate": None, "face_count": 0, "note": "The installed OpenCV build does not include the optional Haar face detector. No deepfake conclusion was made."}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return {"mode": "DEMO HEURISTIC", "prediction": "NO FACE DETECTED", "manipulation_probability_estimate": None, "face_count": 0, "note": "No face region was available for deepfake-model analysis."}
    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
    pad = int(max(w, h) * .15)
    crop = image[max(0, y-pad):min(image.shape[0], y+h+pad), max(0, x-pad):min(image.shape[1], x+w+pad)]
    try:
        result = predict(crop)
        result.update({"face_count": int(len(faces)), "face_box": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)}})
        return result
    except Exception:
        log_failure(logger, ErrorCode.FORENSICS_MODEL_UNAVAILABLE,
                    "Deepfake checkpoint could not be loaded")
        return {"mode": "DEMO HEURISTIC", "prediction": "MODEL UNAVAILABLE", "manipulation_probability_estimate": None, "face_count": int(len(faces)), "error_code": ErrorCode.FORENSICS_MODEL_UNAVAILABLE.value, "note": public_message(ErrorCode.FORENSICS_MODEL_UNAVAILABLE)}
