"""Test inference for the improved Identity V2 prototype only."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import joblib
import numpy as np
from insightface.app import FaceAnalysis


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "datasets" / "identity_v2" / "source_faces"
MODEL_PATH = ROOT / "models" / "identity_impersonation_model_v2_improved.joblib"


class VerificationError(ValueError):
    """Raised when an image cannot produce exactly one valid face embedding."""


def load_model() -> dict:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Improved V2 model not found: {MODEL_PATH}")
    package = joblib.load(MODEL_PATH)
    if package.get("model_version") != "V2 IMPROVED PROTOTYPE":
        raise RuntimeError("Loaded artifact is not the improved V2 prototype")
    if package.get("feature_dimension") != 513:
        raise RuntimeError("Improved model does not use the expected 513-feature contract")
    return package


def load_insightface() -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def embedding(app: FaceAnalysis, path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise VerificationError(f"Unreadable image: {path.name}")
    faces = app.get(image)
    if len(faces) != 1:
        raise VerificationError(f"Expected exactly one detectable face in {path.name}; found {len(faces)}")
    values = np.asarray(faces[0].embedding, dtype=np.float32)
    norm = float(np.linalg.norm(values))
    if values.size != 512 or not np.isfinite(values).all() or norm == 0:
        raise VerificationError(f"Invalid 512-D ArcFace embedding: {path.name}")
    return values / norm


def verify(app: FaceAnalysis, package: dict, reference: Path, presented: Path) -> tuple[str, float, float]:
    reference_embedding = embedding(app, reference)
    presented_embedding = embedding(app, presented)
    features = np.concatenate([
        np.abs(reference_embedding - presented_embedding),
        np.asarray([np.dot(reference_embedding, presented_embedding)], dtype=np.float32),
    ]).reshape(1, -1)
    probability = float(package["model"].predict_proba(features)[0, 1])
    threshold = float(package["classification_threshold"])
    prediction = "IMPERSONATION" if probability >= threshold else "MATCH"
    cosine = float(np.dot(reference_embedding, presented_embedding))
    return prediction, probability, cosine


def main() -> None:
    package = load_model()
    names = [str(name) for name in package["selected_filenames"]]
    if len(names) != 90 or len(set(names)) != 90:
        raise RuntimeError(f"Improved model does not contain 90 unique identities: {len(names)}")
    missing = [name for name in names if not (SOURCE_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Selected source images missing: {missing}")

    identity_a, identity_b, identity_c = names[:3]
    cases = [
        (identity_a, identity_a, "MATCH"),
        (identity_a, identity_b, "IMPERSONATION"),
        (identity_b, identity_b, "MATCH"),
        (identity_b, identity_c, "IMPERSONATION"),
    ]
    print("IDENTITY V2 IMPROVED PROTOTYPE VERIFICATION")
    print(f"Model: {MODEL_PATH}")
    print(f"Identities in model: {len(names)}")
    print(f"Classification threshold: {package['classification_threshold']:.6f}")
    print()
    print("Reference | Presented | Expected | Predicted | Score | PASS/FAIL")
    print("-" * 100)
    app = load_insightface()
    failures = 0
    for reference_name, presented_name, expected in cases:
        predicted, probability, cosine = verify(
            app, package, SOURCE_DIR / reference_name, SOURCE_DIR / presented_name
        )
        passed = predicted == expected
        failures += not passed
        print(
            f"{reference_name} | {presented_name} | {expected} | {predicted} | "
            f"{probability:.6f} (impersonation; cosine={cosine:.6f}) | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    invalid_passed = False
    with tempfile.TemporaryDirectory() as temporary_directory:
        invalid_path = Path(temporary_directory) / "invalid.png"
        if not cv2.imwrite(str(invalid_path), np.zeros((256, 256, 3), dtype=np.uint8)):
            raise RuntimeError("Could not create temporary invalid test image")
        try:
            verify(app, package, SOURCE_DIR / identity_a, invalid_path)
        except VerificationError as error:
            invalid_passed = True
            print()
            print(f"Invalid image test: PASS ({error})")
        else:
            print()
            print("Invalid image test: FAIL (no validation error was raised)")

    passed_count = len(cases) - failures + int(invalid_passed)
    print()
    print(f"Verification cases passed: {passed_count}/{len(cases) + 1}")
    if failures or not invalid_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()