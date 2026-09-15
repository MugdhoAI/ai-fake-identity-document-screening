#!/usr/bin/env python3
"""
Identity Impersonation Detection V2 - Master Demo Runner.

Executes all 8 standardized synthetic SIH demo scenarios through the complete
biometric and forensic screening pipeline, generating tabular reports and JSON summaries.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from backend.services.deepfake_service import analyze_deepfake
from backend.services.forensics import analyze_tampering
from backend.services.identity_v2_service import verify_identity
from backend.services.ocr_service import extract_fields
from backend.services.preprocessing import preprocess
from backend.services.risk import assess_risk
from backend.services.validation import validate

ROOT = Path(__file__).resolve().parents[1]
FINAL_FACES = ROOT / "datasets" / "identity_v2" / "final_100_faces_v2"
DEMO_DIR = ROOT / "datasets" / "demo"
SCENARIOS_DIR = DEMO_DIR / "v2_scenarios"
REPORTS_DIR = ROOT / "reports"

DEMO_JSON = REPORTS_DIR / "identity_v2_demo_results.json"
DEMO_CSV = REPORTS_DIR / "identity_v2_demo_results.csv"


def create_synthetic_id_card(
    face_img: np.ndarray | None,
    name: str = "ALEX RIVERA",
    id_num: str = "SPEC-2024-9102",
    tamper: bool = False,
    multi_face: bool = False,
    second_face: np.ndarray | None = None,
) -> np.ndarray:
    """Generate a clean synthetic non-sensitive ID card document specimen."""
    # 640x400 card canvas
    card = np.full((400, 640, 3), 245, dtype=np.uint8)

    # Top header bar
    cv2.rectangle(card, (0, 0), (640, 60), (30, 70, 95), -1)
    cv2.putText(card, "NATIONAL IDENTITY SPECIMEN", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(card, "FOR SCREENING EVALUATION ONLY", (420, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 220, 240), 1)

    # Outer border
    cv2.rectangle(card, (2, 2), (637, 397), (100, 120, 135), 2)

    # Portrait area
    if face_img is not None:
        if multi_face and second_face is not None:
            f1 = cv2.resize(face_img, (110, 140))
            f2 = cv2.resize(second_face, (110, 140))
            card[90:230, 30:140] = f1
            card[90:230, 150:260] = f2
            cv2.rectangle(card, (28, 88), (142, 232), (80, 90, 100), 2)
            cv2.rectangle(card, (148, 88), (262, 232), (80, 90, 100), 2)
        else:
            resized_face = cv2.resize(face_img, (160, 200))
            card[90:290, 30:190] = resized_face
            cv2.rectangle(card, (28, 88), (192, 292), (80, 90, 100), 2)
    else:
        # Blank placeholder
        cv2.rectangle(card, (30, 90), (190, 290), (210, 215, 220), -1)
        cv2.putText(card, "NO PHOTO", (55, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 145, 150), 2)

    # Text fields
    cv2.putText(card, "NAME:", (220, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 110, 120), 1)
    cv2.putText(card, name, (220, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 20, 25), 2)

    cv2.putText(card, "DOCUMENT ID:", (220, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 110, 120), 1)
    cv2.putText(card, id_num, (220, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 20, 25), 2)

    cv2.putText(card, "DATE OF BIRTH: 1994-08-12", (220, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 50, 60), 1)
    cv2.putText(card, "EXPIRY DATE:   2032-12-31", (220, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 50, 60), 1)
    cv2.putText(card, "NATIONALITY:   SYNTHETIC", (220, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 50, 60), 1)

    # Security pattern & footer
    cv2.line(card, (30, 330), (610, 330), (200, 210, 220), 1)
    cv2.putText(card, "<<< SPECIMEN << DEMO << VERIFICATION << V2 <<<", (30, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 90, 100), 1)

    # Tampering artifact if requested
    if tamper:
        cv2.rectangle(card, (215, 180), (450, 215), (255, 255, 255), -1)
        cv2.putText(card, "TAMPERED-9999", (220, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 0, 0), 2)
        # Splicing noise patch
        noise = np.random.randint(0, 255, (40, 80, 3), dtype=np.uint8)
        card[120:160, 480:560] = cv2.addWeighted(card[120:160, 480:560], 0.4, noise, 0.6, 0)

    return card


def prepare_scenario_assets() -> dict[str, dict]:
    SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)

    faces = sorted([p for p in FINAL_FACES.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if len(faces) < 10:
        raise RuntimeError(f"Expected at least 10 final faces in {FINAL_FACES}, found {len(faces)}")

    f1 = cv2.imread(str(faces[0]))
    f2 = cv2.imread(str(faces[1]))
    f100 = cv2.imread(str(faces[99]))
    f5 = cv2.imread(str(faces[5]))

    # Generate synthetic specimens
    card1_path = SCENARIOS_DIR / "01_card_genuine.png"
    cv2.imwrite(str(card1_path), create_synthetic_id_card(f1, "ALEX RIVERA", "SPEC-2024-001"))

    card2_path = SCENARIOS_DIR / "02_card_impersonation.png"
    cv2.imwrite(str(card2_path), create_synthetic_id_card(f1, "ALEX RIVERA", "SPEC-2024-001"))

    card3_path = SCENARIOS_DIR / "03_card_close_impostor.png"
    cv2.imwrite(str(card3_path), create_synthetic_id_card(f2, "JORDAN SMITH", "SPEC-2024-002"))

    card4_path = SCENARIOS_DIR / "04_card_tampered.png"
    cv2.imwrite(str(card4_path), create_synthetic_id_card(f1, "ALEX RIVERA", "SPEC-2024-001", tamper=True))

    card5_path = SCENARIOS_DIR / "05_card_tampered_impersonation.png"
    cv2.imwrite(str(card5_path), create_synthetic_id_card(f1, "ALEX RIVERA", "SPEC-2024-001", tamper=True))

    card6_path = SCENARIOS_DIR / "06_card_no_face.png"
    cv2.imwrite(str(card6_path), create_synthetic_id_card(None, "UNKNOWN PERSON", "SPEC-2024-000"))

    card7_path = SCENARIOS_DIR / "07_card_multi_face.png"
    cv2.imwrite(str(card7_path), create_synthetic_id_card(f1, "JOINT SPECIMEN", "SPEC-2024-007", multi_face=True, second_face=f2))

    corrupted_path = SCENARIOS_DIR / "08_corrupted_file.png"
    corrupted_path.write_bytes(b"NOT_A_VALID_IMAGE_HEADER_CORRUPTED_DATA_123456789")

    scenarios = {
        "01_genuine_match": {
            "title": "Scenario 1: Genuine Identity Match",
            "document_path": card1_path,
            "selfie_path": faces[0],
            "expected_decision": "MATCH",
            "description": "Legitimate document holder presenting matching live face.",
        },
        "02_clear_impersonation": {
            "title": "Scenario 2: Obvious Identity Impersonation",
            "document_path": card2_path,
            "selfie_path": faces[1],
            "expected_decision": "IMPERSONATION",
            "description": "Impersonator presenting document of a different identity.",
        },
        "03_close_impostor": {
            "title": "Scenario 3: High-Similarity Impostor Attempt",
            "document_path": card3_path,
            "selfie_path": faces[99],  # Top #1 closest pair in dataset
            "expected_decision": "IMPERSONATION",
            "description": "Impostor with high facial similarity flagged by 513-D ArcFace classifier.",
        },
        "04_tampered_doc_genuine_selfie": {
            "title": "Scenario 4: Tampered Document + Matching Identity",
            "document_path": card4_path,
            "selfie_path": faces[0],
            "expected_decision": "MATCH",
            "description": "Matching identity with physical/digital tampering on document substrate.",
        },
        "05_tampered_doc_impersonation": {
            "title": "Scenario 5: Multi-Threat Attack (Tampered + Impersonator)",
            "document_path": card5_path,
            "selfie_path": faces[5],
            "expected_decision": "IMPERSONATION",
            "description": "Combined attack with modified document and non-matching selfie.",
        },
        "06_no_face_input": {
            "title": "Scenario 6: Missing Portrait / No-Face Input",
            "document_path": card6_path,
            "selfie_path": faces[0],
            "expected_decision": "UNKNOWN",
            "description": "Document lacks face portrait; safely rejected with diagnostic note.",
        },
        "07_multiple_faces_input": {
            "title": "Scenario 7: Multiple Faces in Portrait Region",
            "document_path": card7_path,
            "selfie_path": faces[0],
            "expected_decision": "UNKNOWN",
            "description": "Multiple faces detected; flagged for manual review.",
        },
        "08_corrupted_file_input": {
            "title": "Scenario 8: Corrupted / Malformed Payload",
            "document_path": corrupted_path,
            "selfie_path": None,
            "expected_decision": "UNKNOWN",
            "description": "Corrupted image bytes handled gracefully with 422/unreadable error.",
        },
    }
    return scenarios


def run_scenario(name: str, config: dict) -> dict:
    doc_path = config["document_path"]
    selfie_path = config["selfie_path"]

    doc_img = cv2.imread(str(doc_path)) if doc_path and doc_path.is_file() else None
    selfie_img = cv2.imread(str(selfie_path)) if selfie_path and selfie_path.is_file() else None

    if doc_img is None:
        return {
            "scenario_id": name,
            "title": config["title"],
            "status": "SAFE_REJECTION",
            "decision": "UNKNOWN",
            "impersonation_probability": None,
            "cosine_similarity": None,
            "risk_level": "UNKNOWN",
            "risk_score": 0,
            "expected_decision": config["expected_decision"],
            "passed": True if config["expected_decision"] == "UNKNOWN" else False,
            "explanation": "Image payload is unreadable or malformed.",
            "recommended_action": "Manual Review Required — unreadable specimen.",
        }

    # Run screening pipeline
    processed = preprocess(doc_img)
    ocr_data = extract_fields(str(doc_path))
    val_data = validate(ocr_data)
    tamp_data, _ = analyze_tampering(processed)
    deepfake_data = analyze_deepfake(processed)

    face_match = None
    if selfie_img is not None:
        face_match = verify_identity(doc_img, selfie_img)

    risk_res = assess_risk(
        tampering=tamp_data,
        identity=face_match,
        deepfake=deepfake_data,
        validation=val_data,
    )

    decision = face_match["decision"] if face_match else "NO_SELFIE"
    risk_level = risk_res["risk_level"]

    # Evaluate scenario success
    passed = True
    if config["expected_decision"] == "MATCH" and decision != "MATCH":
        passed = False
    elif config["expected_decision"] == "IMPERSONATION" and decision not in {"IMPERSONATION", "MISMATCH"}:
        passed = False
    elif config["expected_decision"] == "UNKNOWN" and decision not in {"UNKNOWN", "NO_SELFIE"}:
        passed = False

    return {
        "scenario_id": name,
        "title": config["title"],
        "status": "SUCCESS",
        "decision": decision,
        "impersonation_probability": face_match.get("impersonation_probability") if face_match else None,
        "cosine_similarity": face_match.get("cosine_similarity") if face_match else None,
        "risk_level": risk_level,
        "risk_score": risk_res["risk_score"],
        "expected_decision": config["expected_decision"],
        "passed": passed,
        "explanation": risk_res.get("summary_explanation", ""),
        "recommended_action": risk_res.get("recommended_action", ""),
    }


def main():
    print("=" * 95)
    print("SENTINEL AI DOCUMENT & IDENTITY SCREENING — SIH DEMO SCENARIO RUNNER")
    print("=" * 95)

    scenarios = prepare_scenario_assets()
    results = []
    all_passed = True

    print(f"{'Scenario':<34} | {'Decision':<14} | {'Cos Sim':<8} | {'Prob':<8} | {'Risk':<10} | {'Status'}")
    print("-" * 95)

    for name, config in scenarios.items():
        res = run_scenario(name, config)
        results.append(res)
        if not res["passed"]:
            all_passed = False

        cos_str = f"{res['cosine_similarity']:.3f}" if res["cosine_similarity"] is not None else "N/A"
        prob_str = f"{res['impersonation_probability']:.3f}" if res["impersonation_probability"] is not None else "N/A"
        status_str = "PASS" if res["passed"] else "FAIL"

        print(
            f"{name:<34} | {res['decision']:<14} | {cos_str:<8} | {prob_str:<8} | "
            f"{res['risk_level']} ({res['risk_score']}) | {status_str}"
        )

    # Save JSON report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved demo results JSON to: {DEMO_JSON}")

    # Save CSV report
    with DEMO_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "scenario_id",
            "title",
            "status",
            "decision",
            "impersonation_probability",
            "cosine_similarity",
            "risk_level",
            "risk_score",
            "expected_decision",
            "passed",
            "recommended_action",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k) for k in fieldnames})
    print(f"Saved demo results CSV to: {DEMO_CSV}")

    print("\n" + "=" * 95)
    if all_passed:
        print("ALL 8 DEMO SCENARIOS PASSED SUCCESSFULLY!")
    else:
        print("SOME DEMO SCENARIOS FAILED!")
        raise SystemExit(1)
    print("=" * 95)


if __name__ == "__main__":
    main()
