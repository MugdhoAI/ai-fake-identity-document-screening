"""Train the non-final Identity V2 verification prototype from selected portraits."""

from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

import cv2
import joblib
import numpy as np
from insightface.app import FaceAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "datasets" / "identity_v2" / "source_faces"
SELECTION_PATH = ROOT / "reports" / "identity_v2_identity_selection.csv"
MODEL_PATH = ROOT / "models" / "identity_impersonation_model_v2_prototype.joblib"
EMBEDDING_PATH = ROOT / "models" / "identity_v2_prototype_embeddings.npz"
METADATA_PATH = ROOT / "models" / "identity_v2_prototype_metadata.json"
SEED = 42
EXPECTED_IDENTITIES = 90


def load_selected_paths() -> list[Path]:
    if not SELECTION_PATH.exists():
        raise FileNotFoundError(f"Selection manifest not found: {SELECTION_PATH}")

    with SELECTION_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = [row["filename"] for row in rows if row.get("selected", "").upper() == "TRUE"]
    if len(names) != EXPECTED_IDENTITIES or len(set(names)) != len(names):
        raise RuntimeError(
            f"Expected {EXPECTED_IDENTITIES} unique selected identities, found {len(names)}."
        )

    paths = [SOURCE_DIR / name for name in sorted(names)]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Selected source images missing: {missing}")
    return paths


def load_insightface() -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def extract_embedding(app: FaceAnalysis, image: np.ndarray, path: Path) -> np.ndarray:
    faces = app.get(image)
    if len(faces) != 1:
        raise RuntimeError(f"Expected exactly one face in {path.name}, found {len(faces)}")
    embedding = np.asarray(faces[0].embedding, dtype=np.float32)
    if embedding.size != 512 or not np.isfinite(embedding).all():
        raise RuntimeError(f"Invalid 512-D embedding in {path.name}")
    norm = float(np.linalg.norm(embedding))
    if norm == 0:
        raise RuntimeError(f"Zero-norm embedding in {path.name}")
    return embedding / norm


def extract_views(app: FaceAnalysis, paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    base_embeddings = []
    flipped_embeddings = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Unreadable selected source image: {path}")
        base_embeddings.append(extract_embedding(app, image, path))
        flipped_embeddings.append(extract_embedding(app, cv2.flip(image, 1), path))
    return np.asarray(base_embeddings, dtype=np.float32), np.asarray(flipped_embeddings, dtype=np.float32)


def split_identities(names: list[str]) -> dict[str, list[int]]:
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(names))
    train_count = int(round(len(names) * 0.70))
    validation_count = int(round(len(names) * 0.15))
    return {
        "train": sorted(indices[:train_count].tolist()),
        "validation": sorted(indices[train_count:train_count + validation_count].tolist()),
        "test": sorted(indices[train_count + validation_count:].tolist()),
    }


def pair_features(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    difference = np.abs(left - right)
    cosine = np.sum(left * right, axis=1, keepdims=True)
    return np.concatenate([difference, cosine], axis=1).astype(np.float32)


def make_pairs(
    identity_indices: list[int], base: np.ndarray, flipped: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    positive_pairs = [(index, index, 0, 1) for index in identity_indices]
    negative_pairs = [
        (left, right, view_left, view_right)
        for left, right in combinations(identity_indices, 2)
        for view_left in (0, 1)
        for view_right in (0, 1)
    ]
    rng = np.random.default_rng(SEED + len(identity_indices))
    rng.shuffle(negative_pairs)
    negative_pairs = negative_pairs[: len(positive_pairs) * 3]

    pairs = positive_pairs + negative_pairs
    labels = np.asarray([0] * len(positive_pairs) + [1] * len(negative_pairs), dtype=np.int32)
    left_embeddings = np.asarray([
        (base if left_view == 0 else flipped)[left] for left, _, left_view, _ in pairs
    ])
    right_embeddings = np.asarray([
        (base if right_view == 0 else flipped)[right] for _, right, _, right_view in pairs
    ])
    return pair_features(left_embeddings, right_embeddings), labels


def choose_threshold(model: RandomForestClassifier, features: np.ndarray, labels: np.ndarray) -> float:
    probabilities = model.predict_proba(features)[:, 1]
    candidates = np.unique(np.concatenate([np.array([0.0, 1.0]), probabilities]))
    scores = [(f1_score(labels, probabilities >= threshold, zero_division=0), -threshold, threshold) for threshold in candidates]
    return max(scores)[2]


def evaluate(model: RandomForestClassifier, features: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, object]:
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= threshold).astype(np.int32)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "samples": int(len(labels)),
        "positive_pairs": int(np.sum(labels == 0)),
        "negative_pairs": int(np.sum(labels == 1)),
    }


def main() -> None:
    if MODEL_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing prototype model: {MODEL_PATH}")
    if EMBEDDING_PATH.exists() or METADATA_PATH.exists():
        raise FileExistsError("Refusing to overwrite existing V2 prototype cache or metadata.")

    paths = load_selected_paths()
    names = [path.name for path in paths]
    print("IDENTITY V2 PROTOTYPE TRAINING (90 SELECTED IDENTITIES)")
    print(f"Selection manifest: {SELECTION_PATH}")
    print(f"Source directory: {SOURCE_DIR}")
    print(f"Selected identities: {len(paths)}")
    print("All selected source files exist and will be validated with InsightFace Buffalo_L.")

    app = load_insightface()
    base_embeddings, flipped_embeddings = extract_views(app, paths)
    splits = split_identities(names)
    if set(splits["train"]) & set(splits["validation"]) or set(splits["train"]) & set(splits["test"]) or set(splits["validation"]) & set(splits["test"]):
        raise RuntimeError("Identity leakage detected between splits")
    print(f"Train identities: {len(splits['train'])}")
    print(f"Validation identities: {len(splits['validation'])}")
    print(f"Test identities: {len(splits['test'])}")

    split_data = {
        split: make_pairs(indices, base_embeddings, flipped_embeddings)
        for split, indices in splits.items()
    }
    train_features, train_labels = split_data["train"]
    validation_features, validation_labels = split_data["validation"]
    test_features, test_labels = split_data["test"]
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
    model.fit(train_features, train_labels)
    threshold = choose_threshold(model, validation_features, validation_labels)
    results = evaluate(model, test_features, test_labels, threshold)
    validation_results = evaluate(model, validation_features, validation_labels, threshold)

    metadata = {
        "model_version": "V2 PROTOTYPE",
        "prototype_warning": "Trained with 90 selected identities; not the final 100-identity dataset.",
        "seed": SEED,
        "insightface_model": "buffalo_l",
        "embedding_dimension": 512,
        "feature_type": "absolute_embedding_difference_plus_cosine_similarity",
        "classification_threshold": threshold,
        "identity_count": len(names),
        "split_identity_counts": {key: len(value) for key, value in splits.items()},
        "split_identities": {key: [names[index] for index in value] for key, value in splits.items()},
        "selected_filenames": names,
        "validation_metrics": validation_results,
        "test_metrics": results,
    }
    model_package = {
        "model": model,
        "model_version": "V2 PROTOTYPE",
        "prototype_identity_count": len(names),
        "feature_type": metadata["feature_type"],
        "classification_threshold": threshold,
        "labels": {0: "genuine", 1: "impersonation"},
        "selected_filenames": names,
        "split_identity_counts": metadata["split_identity_counts"],
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_package, MODEL_PATH)
    np.savez_compressed(EMBEDDING_PATH, filenames=np.asarray(names), embeddings=base_embeddings, flipped_embeddings=flipped_embeddings)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Positive pairs: train={len(train_labels[train_labels == 0])}, validation={len(validation_labels[validation_labels == 0])}, test={len(test_labels[test_labels == 0])}")
    print(f"Negative pairs: train={len(train_labels[train_labels == 1])}, validation={len(validation_labels[validation_labels == 1])}, test={len(test_labels[test_labels == 1])}")
    print(f"Validation-selected classification threshold: {threshold:.6f}")
    print("Held-out test metrics:")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"):
        print(f"  {key}: {results[key]}")
    print(f"Prototype model: {MODEL_PATH}")
    print(f"Embedding cache: {EMBEDDING_PATH}")
    print(f"Metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()