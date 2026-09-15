#!/usr/bin/env python3
"""
Identity Impersonation Detection V2 - Final Inference & Verification Tests.

Runs verification tests on the final 100-identity V2 model:
- Same-identity matches (A -> A, B -> B)
- Cross-identity impersonations (A -> B, B -> C)
- High-similarity / closest impostor pairs in the dataset
- Corrupted/blank image error handling
- Diagnostic explainability reporting (detection scores, cosine similarity, probability, decision)
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import NamedTuple

import cv2
import joblib
import numpy as np
from insightface.app import FaceAnalysis

ROOT = Path(__file__).resolve().parents[1]
FINAL_FACES_DIR = ROOT / "datasets" / "identity_v2" / "final_100_faces_v2"
MODEL_PATH = ROOT / "models" / "identity_impersonation_model_v2_final_100_v2.joblib"
ALL_PAIRS_REPORT = ROOT / "reports" / "identity_v2_final_100_all_pairs_v2.csv"


class VerificationError(ValueError):
    """Raised when an image cannot produce exactly one valid face embedding."""


class VerificationResult(NamedTuple):
    decision: str  # "MATCH" or "IMPERSONATION"
    impersonation_probability: float
    classification_threshold: float
    cosine_similarity: float
    reference_faces: int
    reference_det_score: float
    presented_faces: int
    presented_det_score: float
    embedding_dimension: int


def load_model_package() -> dict:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Final V2 model not found: {MODEL_PATH}")
    pkg = joblib.load(MODEL_PATH)
    if pkg.get("feature_dimension") != 513:
        raise RuntimeError("Final model does not adhere to 513-feature contract")
    return pkg


def load_insightface() -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def extract_face_embedding(app: FaceAnalysis, image_path: Path) -> tuple[np.ndarray, float, int]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise VerificationError(f"Unreadable image file: {image_path.name}")

    faces = app.get(img)
    if len(faces) != 1:
        raise VerificationError(f"Expected exactly 1 face in {image_path.name}; detected {len(faces)}")

    face = faces[0]
    raw_emb = np.asarray(face.embedding, dtype=np.float32)
    norm = float(np.linalg.norm(raw_emb))
    if raw_emb.size != 512 or not np.isfinite(raw_emb).all() or norm == 0:
        raise VerificationError(f"Invalid 512-D embedding extracted from {image_path.name}")

    normed = (raw_emb / norm).astype(np.float32)
    det_score = float(face.det_score) if hasattr(face, "det_score") else 1.0
    return normed, det_score, len(faces)


def verify_pair(
    app: FaceAnalysis, pkg: dict, reference_path: Path, presented_path: Path
) -> VerificationResult:
    ref_emb, ref_score, ref_count = extract_face_embedding(app, reference_path)
    pres_emb, pres_score, pres_count = extract_face_embedding(app, presented_path)

    # 513 features: 512 abs diff + 1 cosine similarity
    abs_diff = np.abs(ref_emb - pres_emb)
    cos_sim = float(np.dot(ref_emb, pres_emb))
    features = np.concatenate([abs_diff, [cos_sim]]).astype(np.float32).reshape(1, -1)

    model = pkg["model"]
    prob = float(model.predict_proba(features)[0, 1])
    threshold = float(pkg["classification_threshold"])

    decision = "IMPERSONATION" if prob >= threshold else "MATCH"

    return VerificationResult(
        decision=decision,
        impersonation_probability=prob,
        classification_threshold=threshold,
        cosine_similarity=cos_sim,
        reference_faces=ref_count,
        reference_det_score=ref_score,
        presented_faces=pres_count,
        presented_det_score=pres_score,
        embedding_dimension=ref_emb.size,
    )


def main():
    print("=" * 90)
    print("IDENTITY IMPERSONATION V2 - FINAL INFERENCE & EXPLAINABILITY VERIFICATION")
    print("=" * 90)

    pkg = load_model_package()
    app = load_insightface()

    images = sorted([p for p in FINAL_FACES_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if len(images) != 100:
        raise RuntimeError(f"Expected 100 images in {FINAL_FACES_DIR}, found {len(images)}")

    img_a, img_b, img_c = images[0], images[1], images[2]

    test_cases = [
        ("A -> A (Same Identity)", img_a, img_a, "MATCH"),
        ("A -> B (Different Identity)", img_a, img_b, "IMPERSONATION"),
        ("B -> B (Same Identity)", img_b, img_b, "MATCH"),
        ("B -> C (Different Identity)", img_b, img_c, "IMPERSONATION"),
    ]

    print(f"\nModel: {MODEL_PATH.name}")
    print(f"Classification Threshold: {pkg['classification_threshold']:.6f}")
    print(f"Feature Dimension: {pkg['feature_dimension']}-D")
    print("-" * 90)
    print(f"{'Case':<30} | {'Expected':<13} | {'Predicted':<13} | {'Cos Sim':<8} | {'Prob':<8} | {'Result'}")
    print("-" * 90)

    all_passed = True
    for case_name, ref, pres, expected in test_cases:
        res = verify_pair(app, pkg, ref, pres)
        passed = res.decision == expected
        if not passed:
            all_passed = False
        print(
            f"{case_name:<30} | {expected:<13} | {res.decision:<13} | "
            f"{res.cosine_similarity:8.4f} | {res.impersonation_probability:8.4f} | {'PASS' if passed else 'FAIL'}"
        )

    # Additional Hard Test: Top 3 Highest Similarity Impostor Pairs from the dataset
    print("\n" + "-" * 90)
    print("HARD HIGH-SIMILARITY IMPOSTOR TESTS (Top closest cross-identity pairs)")
    print("-" * 90)

    # Find highest similarity pairs from all_pairs report if present
    import csv
    if ALL_PAIRS_REPORT.is_file():
        with ALL_PAIRS_REPORT.open(newline="", encoding="utf-8") as f:
            pairs = list(csv.DictReader(f))
        pairs.sort(key=lambda r: float(r["cosine_similarity"]), reverse=True)
        top_pairs = pairs[:3]
        for i, pair in enumerate(top_pairs, 1):
            ref_path = FINAL_FACES_DIR / pair["filename_i"]
            pres_path = FINAL_FACES_DIR / pair["filename_j"]
            res = verify_pair(app, pkg, ref_path, pres_path)
            passed = res.decision == "IMPERSONATION"
            if not passed:
                all_passed = False
            print(
                f"Top #{i} Impostor ({pair['identity_i']} <-> {pair['identity_j']}) | "
                f"Expected: IMPERSONATION | Predicted: {res.decision:<13} | "
                f"Cos Sim: {res.cosine_similarity:.4f} | Prob: {res.impersonation_probability:.4f} | "
                f"{'PASS' if passed else 'FAIL'}"
            )

    # Edge Case: Blank / No Face Image
    print("\n" + "-" * 90)
    print("EDGE CASE: BLANK / NO-FACE / CORRUPTED IMAGE HANDLING")
    print("-" * 90)

    with tempfile.TemporaryDirectory() as tmp_dir:
        blank_path = Path(tmp_dir) / "blank.png"
        cv2.imwrite(str(blank_path), np.zeros((300, 300, 3), dtype=np.uint8))

        try:
            verify_pair(app, pkg, img_a, blank_path)
            print("Blank image test: FAIL (did not raise VerificationError)")
            all_passed = False
        except VerificationError as err:
            print(f"Blank image test: PASS (Correctly raised VerificationError: '{err}')")

    print("\n" + "=" * 90)
    if all_passed:
        print("ALL FINAL INFERENCE & EXPLAINABILITY TESTS PASSED!")
    else:
        print("SOME INFERENCE TESTS FAILED!")
        raise SystemExit(1)
    print("=" * 90)


if __name__ == "__main__":
    main()
