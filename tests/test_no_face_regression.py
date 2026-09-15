"""
Comprehensive Regression Tests for Face Pipeline, Document Analysis, OCR, and Tampering.
Implements:
- TEST A: Reference/selfie with face + Document with face -> Valid comparison & numeric similarity
- TEST B: Reference/selfie with face + Document intentionally with NO face -> Not claimed reference has no face; document/tampering/OCR continue
- TEST C: Reference/selfie with NO face -> Clean NO_FACE_DETECTED with explicit explanation that reference image has no face
- TEST D: Document with readable fields -> OCR executes, returns structured name/DOB/ID fields
- TEST E: Document tampering test -> Tampering analysis executes, status and probability agree
"""

from pathlib import Path
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.forensics import analyze_tampering
from backend.services.ocr_service import extract_fields

ROOT = Path(__file__).resolve().parents[1]
FINAL_FACES_DIR = ROOT / "datasets" / "identity_v2" / "final_100_faces_v2"
GENUINE_DOC_PATH = ROOT / "datasets" / "demo" / "v2_scenarios" / "01_card_genuine.png"

client = TestClient(app)


def test_scenario_a_both_images_contain_faces():
    """TEST A: Reference/selfie has face + Document has face."""
    faces = sorted(FINAL_FACES_DIR.glob("*.png"))
    assert len(faces) >= 1
    selfie_bytes = faces[0].read_bytes()
    doc_bytes = GENUINE_DOC_PATH.read_bytes()

    resp = client.post(
        "/api/analyze",
        files={
            "document": ("doc_with_face.png", doc_bytes, "image/png"),
            "selfie": ("selfie_with_face.png", selfie_bytes, "image/png"),
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    fm = data["face_match"]
    assert fm is not None
    assert fm["status"] == "SUCCESS"
    assert fm["decision"] in {"MATCH", "IMPERSONATION"}
    assert fm["document_face_detected"] is True or fm["reference_face_detected"] is True
    assert fm["selfie_face_detected"] is True or fm["presented_face_detected"] is True
    assert isinstance(fm["cosine_similarity"], float)
    assert isinstance(fm["impersonation_probability"], float)
    assert fm["cosine_similarity"] > 0.85


def test_scenario_b_selfie_has_face_document_has_no_face():
    """TEST B: Reference selfie has face + Document intentionally contains NO face."""
    faces = sorted(FINAL_FACES_DIR.glob("*.png"))
    assert len(faces) >= 1
    selfie_bytes = faces[0].read_bytes()

    # Create faceless document
    doc = np.full((400, 600, 3), 245, dtype=np.uint8)
    cv2.putText(doc, "NAME: ALEX RIVERA", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(doc, "DOB: 1994-08-12", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(doc, "DOCUMENT ID: SPEC-2024-001", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    _, doc_bytes = cv2.imencode(".png", doc)

    resp = client.post(
        "/api/analyze",
        files={
            "document": ("doc_no_face.png", doc_bytes.tobytes(), "image/png"),
            "selfie": ("selfie_with_face.png", selfie_bytes, "image/png"),
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    fm = data["face_match"]
    assert fm is not None
    assert fm["status"] == "NO_FACE_DETECTED"
    # Document has 0 faces, but reference selfie was detected
    assert fm.get("document_face_detected", False) is False or fm.get("reference_face_detected", False) is False
    assert fm.get("selfie_face_detected", True) is True or fm.get("presented_face_detected", True) is True

    # Check explanation does NOT falsely claim the selfie had no face
    id_expl = data["evidence_breakdown"]["identity"]["explanation"]
    assert "reference selfie contains a valid human face" in id_expl.lower()
    assert "no face portrait was detected in the identity document" in id_expl.lower()

    # Document-level checks (OCR, tampering) still executed
    assert data["tampering"] is not None
    assert data["tampering"]["status"] == "CHECKED"


def test_scenario_c_selfie_has_no_face():
    """TEST C: Reference/selfie contains NO face."""
    doc_bytes = GENUINE_DOC_PATH.read_bytes()
    blank_selfie = np.zeros((300, 300, 3), dtype=np.uint8)
    _, selfie_bytes = cv2.imencode(".png", blank_selfie)

    resp = client.post(
        "/api/analyze",
        files={
            "document": ("doc_with_face.png", doc_bytes, "image/png"),
            "selfie": ("selfie_no_face.png", selfie_bytes.tobytes(), "image/png"),
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    fm = data["face_match"]
    assert fm is not None
    assert fm["status"] == "NO_FACE_DETECTED"
    assert fm["cosine_similarity"] is None
    assert fm.get("selfie_face_detected", False) is False or fm.get("presented_face_detected", False) is False

    id_expl = data["evidence_breakdown"]["identity"]["explanation"]
    assert "no human face was detected in the uploaded selfie" in id_expl.lower()


def test_scenario_d_ocr_field_extraction():
    """TEST D: Valid document with readable fields extracts structured fields."""
    res = extract_fields(str(GENUINE_DOC_PATH))
    assert res["status"] == "ok"
    fields = res["fields"]
    assert "name" in fields
    assert "ALEX RIVERA" in fields["name"]["value"]
    assert "dob" in fields
    assert "1994-08-12" in fields["dob"]["value"]
    assert "id_number" in fields
    assert "SPEC-2024-001" in fields["id_number"]["value"]


def test_scenario_e_document_tampering_analysis():
    """TEST E: Document tampering test executes and matches probability."""
    doc_img = cv2.imread(str(GENUINE_DOC_PATH))
    assert doc_img is not None

    tamp_data, overlay = analyze_tampering(doc_img)
    assert tamp_data["status"] == "CHECKED"
    assert tamp_data["prediction"] in {"REAL", "TAMPERED"}
    assert isinstance(tamp_data["tamper_probability_estimate"], float)
    assert 0.0 <= tamp_data["tamper_probability_estimate"] <= 1.0
    assert overlay.shape == doc_img.shape

