"""Forced failures must never leak exception text into a response.

Each test raises an exception carrying a unique marker (standing in for a
file path / cache location / library internal), then asserts the marker
is absent from the result, the stable ``error_code`` is present, and the
marker *is* in the server log.
"""

import json
import logging

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

MARKER = "SECRET_MARKER_/home/user/.cache/models/checkpoint.bin"


def assert_no_leak(result: dict, caplog) -> None:
    body = json.dumps(result)
    assert MARKER not in body
    assert "Traceback" not in body
    assert MARKER in caplog.text  # full exception still reaches the log


def test_ocr_failure_returns_code_not_exception(monkeypatch, caplog):
    import backend.services.ocr_service as ocr

    def boom():
        raise RuntimeError(MARKER)

    monkeypatch.setattr(ocr, "get_ocr_reader", boom)
    with caplog.at_level(logging.ERROR):
        result = ocr.extract_fields("whatever.png")
    assert result["status"] == "unavailable"
    assert result["error_code"] == "OCR_ENGINE_UNAVAILABLE"
    assert result["warning"] == "OCR engine could not process the image."
    assert_no_leak(result, caplog)


def test_deepfake_face_detector_failure(monkeypatch, caplog):
    import backend.services.deepfake_service as deepfake

    def boom():
        raise RuntimeError(MARKER)

    monkeypatch.setattr(deepfake, "get_face_analyzer", boom)
    with caplog.at_level(logging.ERROR):
        result = deepfake.analyze_deepfake(np.zeros((10, 10, 3), dtype=np.uint8))
    assert result["status"] == "FACE_DETECTOR_ERROR"
    assert result["error_code"] == "FACE_DETECTOR_UNAVAILABLE"
    assert_no_leak(result, caplog)


class _FakeFace:
    bbox = np.array([1, 1, 9, 9], dtype=float)


class _FakeAnalyzer:
    def get(self, image):
        return [_FakeFace()]


def test_deepfake_model_failure(monkeypatch, caplog):
    import backend.services.deepfake_service as deepfake

    monkeypatch.setattr(deepfake, "get_face_analyzer", lambda: _FakeAnalyzer())

    def boom(crop):
        raise RuntimeError(MARKER)

    monkeypatch.setattr(deepfake, "predict", boom)
    with caplog.at_level(logging.ERROR):
        result = deepfake.analyze_deepfake(np.zeros((20, 20, 3), dtype=np.uint8))
    assert result["status"] == "MODEL_UNAVAILABLE"
    assert result["error_code"] == "DEEPFAKE_MODEL_UNAVAILABLE"
    assert "model_error" not in result
    assert "model_error_message" not in result
    assert_no_leak(result, caplog)


def test_identity_model_failure(monkeypatch, caplog):
    import backend.services.identity_v2_service as identity

    def boom():
        raise FileNotFoundError(MARKER)

    monkeypatch.setattr(identity, "get_v2_model_package", boom)
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    with caplog.at_level(logging.ERROR):
        result = identity.verify_identity(img, img)
    assert result["status"] == "MODEL_UNAVAILABLE"
    assert result["error_code"] == "IDENTITY_MODEL_UNAVAILABLE"
    assert result["note"] == "Verification model could not be loaded."
    assert_no_leak(result, caplog)


def test_forensics_model_failure(monkeypatch, caplog):
    import backend.services.forensics as forensics

    class FakeCascade:
        def __init__(self, path):
            pass

        def detectMultiScale(self, gray, scaleFactor=1.1, minNeighbors=5):
            return [(1, 1, 8, 8)]

    class FakeCv2:
        CascadeClassifier = FakeCascade
        COLOR_BGR2GRAY = 6

        class data:
            haarcascades = "/fake/"

        @staticmethod
        def cvtColor(image, code):
            return image[:, :, 0]

    monkeypatch.setattr(forensics, "cv2", FakeCv2)

    def boom(crop):
        raise RuntimeError(MARKER)

    monkeypatch.setattr(forensics, "predict", boom)
    with caplog.at_level(logging.ERROR):
        result = forensics.analyze_face(np.zeros((20, 20, 3), dtype=np.uint8))
    assert result["prediction"] == "MODEL UNAVAILABLE"
    assert result["error_code"] == "FORENSICS_MODEL_UNAVAILABLE"
    assert "model_error" not in result
    assert_no_leak(result, caplog)


@pytest.fixture(scope="module")
def client():
    from backend.main import app

    @app.get("/__test_boom")
    def boom():
        raise RuntimeError(MARKER)

    @app.get("/__test_http_exception")
    def http_boom():
        raise HTTPException(415, "Upload a PNG, JPEG, or WebP image.")

    return TestClient(app, raise_server_exceptions=False)


def test_unhandled_error_returns_generic_500(client, caplog):
    with caplog.at_level(logging.ERROR):
        response = client.get("/__test_boom")
    assert response.status_code == 500
    assert response.json() == {
        "error_code": "INTERNAL_ERROR",
        "message": "Something went wrong on the server.",
    }
    assert MARKER not in response.text
    assert MARKER in caplog.text


def test_http_exception_keeps_status_and_message(client):
    response = client.get("/__test_http_exception")
    assert response.status_code == 415
    assert response.json()["detail"] == "Upload a PNG, JPEG, or WebP image."


def test_error_code_vocabulary_is_documented():
    from backend.core.errors import PUBLIC_MESSAGES, ErrorCode

    assert set(PUBLIC_MESSAGES) == set(ErrorCode)
    for message in PUBLIC_MESSAGES.values():
        assert "/" not in message  # no paths in public messages
