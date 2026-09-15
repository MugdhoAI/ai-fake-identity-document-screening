"""
Comprehensive Unit and Integration Tests for Identity Impersonation Detection V2 Pipeline.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.identity_v2_service import verify_identity
from backend.services.risk import assess_risk, score

ROOT = Path(__file__).resolve().parents[1]
FINAL_MODEL = ROOT / "models" / "identity_impersonation_model_v2_final_100_v2.joblib"
FINAL_EMBEDDINGS = ROOT / "models" / "identity_v2_final_100_embeddings_v2.npz"
FINAL_PAIRS_CSV = ROOT / "reports" / "identity_v2_final_100_all_pairs_v2.csv"
FINAL_FACES_DIR = ROOT / "datasets" / "identity_v2" / "final_100_faces_v2"

client = TestClient(app)


def test_model_artifact_integrity():
    assert FINAL_MODEL.is_file(), f"Final V2 model file missing at {FINAL_MODEL}"
    pkg = joblib.load(FINAL_MODEL)
    assert pkg.get("feature_dimension") == 513
    assert pkg.get("identity_count") == 100
    assert "classification_threshold" in pkg
    assert 0.0 < float(pkg["classification_threshold"]) < 1.0
    assert pkg["labels"] == {0: "genuine", 1: "impersonation"}


def test_embeddings_cache_shape_and_norm():
    assert FINAL_EMBEDDINGS.is_file(), f"Embeddings cache missing at {FINAL_EMBEDDINGS}"
    data = np.load(FINAL_EMBEDDINGS, allow_pickle=True)
    embeddings = data["embeddings"]
    identity_ids = data["identity_ids"]
    filenames = data["filenames"]

    assert len(identity_ids) == 100
    assert len(filenames) == 100
    assert embeddings.shape == (100, 512)

    norms = np.linalg.norm(embeddings, axis=1)
    np.testing.assert_allclose(norms, 1.0, rtol=1e-4, err_msg="Embeddings must be unit normalized")


def test_pairwise_similarity_stats_guarantee():
    assert FINAL_PAIRS_CSV.is_file(), f"All pairs CSV missing at {FINAL_PAIRS_CSV}"
    with FINAL_PAIRS_CSV.open(newline="", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))

    assert len(pairs) == 4950, f"Expected 4,950 pairs, found {len(pairs)}"
    max_sim = max(float(p["cosine_similarity"]) for p in pairs)
    assert max_sim < 0.60, f"Violation of acceptance criteria: max similarity {max_sim:.6f} >= 0.60"

    violations = [p for p in pairs if float(p["cosine_similarity"]) >= 0.60]
    assert len(violations) == 0, f"Found {len(violations)} pairs >= 0.60"


def test_service_single_face_match():
    images = sorted(FINAL_FACES_DIR.glob("*"))
    assert len(images) >= 2
    img1 = cv2.imread(str(images[0]))

    res = verify_identity(img1, img1)
    assert res["status"] == "SUCCESS"
    assert res["decision"] == "MATCH"
    assert res["prediction"] == "MATCH"
    assert res["impersonation_probability"] is not None
    assert res["impersonation_probability"] < res["classification_threshold"]
    assert res["cosine_similarity"] is not None
    assert res["cosine_similarity"] > 0.95
    assert res["reference_face_detected"] is True
    assert res["presented_face_detected"] is True


def test_service_single_face_impersonation():
    images = sorted(FINAL_FACES_DIR.glob("*"))
    assert len(images) >= 2
    img1 = cv2.imread(str(images[0]))
    img2 = cv2.imread(str(images[1]))

    res = verify_identity(img1, img2)
    assert res["status"] == "SUCCESS"
    assert res["decision"] == "IMPERSONATION"
    assert res["prediction"] == "MISMATCH"
    assert res["impersonation_probability"] is not None
    assert res["impersonation_probability"] >= res["classification_threshold"]
    assert res["cosine_similarity"] is not None
    assert res["cosine_similarity"] < 0.60


def test_service_blank_image():
    images = sorted(FINAL_FACES_DIR.glob("*"))
    img1 = cv2.imread(str(images[0]))
    blank = np.zeros((200, 200, 3), dtype=np.uint8)

    res = verify_identity(img1, blank)
    assert res["status"] in {"NO_FACE_DETECTED", "FACE_VERIFICATION_ERROR"}
    assert res["decision"] == "UNKNOWN"
    assert res["impersonation_probability"] is None
    assert res["reference_face_detected"] is True
    assert res["presented_face_detected"] is False


def test_risk_integration_with_v2_identity():
    # 1. Matching identity + real tampering -> Low risk
    matched_id = {"decision": "MATCH", "prediction": "MATCH", "impersonation_probability": 0.01}
    res_low = assess_risk(
        tampering={"prediction": "REAL", "tamper_probability": 0.05},
        identity=matched_id,
        deepfake={"prediction": "CLEAR"},
    )
    assert res_low["risk_level"] == "LOW"
    assert res_low["signals"]["identity"] == "MATCH"

    # 2. Impersonation identity -> High risk
    impersonated_id = {"decision": "IMPERSONATION", "prediction": "MISMATCH", "impersonation_probability": 0.98}
    res_high = assess_risk(
        tampering={"prediction": "REAL", "tamper_probability": 0.05},
        identity=impersonated_id,
        deepfake={"prediction": "CLEAR"},
    )
    assert res_high["risk_level"] == "HIGH"
    assert res_high["signals"]["identity"] == "MISMATCH"
    assert res_high["requires_manual_review"] is True


def test_api_face_match_endpoint():
    images = sorted(FINAL_FACES_DIR.glob("*"))
    assert len(images) >= 2
    img1_bytes = images[0].read_bytes()
    img2_bytes = images[1].read_bytes()

    # Same face
    resp = client.post(
        "/api/face-match",
        files={
            "document": (images[0].name, img1_bytes, "image/png"),
            "selfie": (images[0].name, img1_bytes, "image/png"),
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["decision"] == "MATCH"
    assert data["status"] == "SUCCESS"

    # Different face
    resp2 = client.post(
        "/api/v2/verify-identity",
        files={
            "document": (images[0].name, img1_bytes, "image/png"),
            "selfie": (images[1].name, img2_bytes, "image/png"),
        },
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["decision"] == "IMPERSONATION"
    assert data2["status"] == "SUCCESS"
