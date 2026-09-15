"""Test inference for the Identity V2 verification prototype."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import joblib
import numpy as np
from insightface.app import FaceAnalysis


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "datasets" / "identity_v2" / "source_faces"
MODEL_PATH = ROOT / "models" / "identity_impersonation_model_v2_prototype.joblib"
EMBEDDING_PATH = ROOT / "models" / "identity_v2_prototype_embeddings.npz"
METADATA_PATH = ROOT / "models" / "identity_v2_prototype_metadata.json"


class VerificationError(ValueError):
    """Raised when a verification input cannot produce one valid face embedding."""


def load_components() -> tuple[dict, dict, np.lib.npyio.NpzFile, FaceAnalysis]:
    if not MODEL_PATH.is_file() or not EMBEDDING_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError("Required V2 prototype model, cache, or metadata is missing")
    model_package = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    cache = np.load(EMBEDDING_PATH)
    if model_package.get("model_version") != "V2 PROTOTYPE":
        raise RuntimeError("Loaded model is not the expected V2 prototype")
    if metadata.get("embedding_dimension") != 512:
        raise RuntimeError("Prototype metadata does not describe 512-D embeddings")
    if metadata.get("feature_type") != "absolute_embedding_difference_plus_cosine_similarity":
        raise RuntimeError("Unsupported prototype feature format")
    if cache["embeddings"].shape[1] != 512:
        raise RuntimeError("Embedding cache does not contain 512-D embeddings")
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return model_package, metadata, cache, app


def extract_embedding(app: FaceAnalysis, path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise VerificationError(f"Unreadable image: {path.name}")
    faces = app.get(image)
    if len(faces) != 1:
        raise VerificationError(
            f"Expected exactly one detectable face in {path.name}; found {len(faces)}"
        )
    embedding = np.asarray(faces[0].embedding, dtype=np.float32)
    norm = float(np.linalg.norm(embedding))
    if embedding.size != 512 or not np.isfinite(embedding).all() or norm == 0:
        raise VerificationError(f"Invalid 512-D ArcFace embedding: {path.name}")
    return embedding / norm


def verify(
    app: FaceAnalysis,
    model_package: dict,
    metadata: dict,
    reference_path: Path,
    presented_path: Path,
) -> tuple[str, float, float]:
    reference = extract_embedding(app, reference_path)
    presented = extract_embedding(app, presented_path)
    features = np.concatenate([
        np.abs(reference - presented),
        np.asarray([np.dot(reference, presented)], dtype=np.float32),
    ]).reshape(1, -1)
    classifier = model_package["model"]
    probability = float(classifier.predict_proba(features)[0, 1])
    threshold = float(metadata["classification_threshold"])
    predicted = "IMPERSONATION" if probability >= threshold else "MATCH"
    cosine_similarity = float(np.dot(reference, presented))
    return predicted, probability, cosine_similarity


def main() -> None:
    model_package, metadata, cache, app = load_components()
    selected = [str(name) for name in metadata["selected_filenames"]]
    if len(selected) != 90 or len(set(selected)) != 90:
        raise RuntimeError(f"Expected 90 unique selected identities, found {len(selected)}")
    missing = [name for name in selected if not (SOURCE_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Selected source images missing: {missing}")
    if set(selected) != set(str(name) for name in cache["filenames"]):
        raise RuntimeError("Embedding cache does not match the selected identity metadata")

    identity_a, identity_b, identity_c = selected[:3]
    cases = [
        (identity_a, identity_a, "MATCH"),
        (identity_a, identity_b, "IMPERSONATION"),
        (identity_b, identity_b, "MATCH"),
        (identity_b, identity_c, "IMPERSONATION"),
    ]
    print("IDENTITY V2 PROTOTYPE VERIFICATION")
    print(f"Model: {MODEL_PATH}")
    print(f"Selected identities: {len(selected)}")
    print(f"Classification threshold: {metadata['classification_threshold']:.6f}")
    print()
    print("Reference | Presented | Expected | Predicted | Score | PASS/FAIL")
    print("-" * 90)
    case_failures = 0
    for reference_name, presented_name, expected in cases:
        predicted, probability, cosine_similarity = verify(
            app,
            model_package,
            metadata,
            SOURCE_DIR / reference_name,
            SOURCE_DIR / presented_name,
        )
        passed = predicted == expected
        case_failures += not passed
        print(
            f"{reference_name} | {presented_name} | {expected} | {predicted} | "
            f"{probability:.6f} (impersonation; cosine={cosine_similarity:.6f}) | "
            f"{'PASS' if passed else 'FAIL'}"
        )

    invalid_passed = False
    with tempfile.TemporaryDirectory() as temporary_directory:
        invalid_path = Path(temporary_directory) / "invalid.png"
        blank = np.zeros((256, 256, 3), dtype=np.uint8)
        if not cv2.imwrite(str(invalid_path), blank):
            raise RuntimeError("Could not create temporary invalid test image")
        try:
            verify(app, model_package, metadata, SOURCE_DIR / identity_a, invalid_path)
        except VerificationError as error:
            print()
            print(f"Invalid image test: PASS ({error})")
            invalid_passed = True
        else:
            print()
            print("Invalid image test: FAIL (no validation error was raised)")

    print()
    passed_count = len(cases) - case_failures + int(invalid_passed)
    print(f"Verification cases passed: {passed_count}/{len(cases) + 1}")
    if case_failures or not invalid_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()