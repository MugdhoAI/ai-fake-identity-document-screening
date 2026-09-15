"""Train an improved, non-final Identity V2 verification prototype."""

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
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "datasets" / "identity_v2" / "source_faces"
SELECTION_PATH = ROOT / "reports" / "identity_v2_identity_selection.csv"
MODEL_PATH = ROOT / "models" / "identity_impersonation_model_v2_improved.joblib"
EMBEDDING_PATH = ROOT / "models" / "identity_v2_improved_embeddings.npz"
METADATA_PATH = ROOT / "models" / "identity_v2_improved_metadata.json"
SEED = 42
EXPECTED_IDENTITIES = 90


def load_selected_paths() -> list[Path]:
    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(f"Selection manifest not found: {SELECTION_PATH}")
    with SELECTION_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = sorted(row["filename"] for row in rows if row.get("selected", "").upper() == "TRUE")
    if len(names) != EXPECTED_IDENTITIES or len(set(names)) != EXPECTED_IDENTITIES:
        raise RuntimeError(f"Expected {EXPECTED_IDENTITIES} unique selected identities, found {len(names)}")
    paths = [SOURCE_DIR / name for name in names]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Selected source images missing: {missing}")
    return paths


def load_insightface() -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def extract_embedding(app: FaceAnalysis, image: np.ndarray, name: str) -> np.ndarray:
    faces = app.get(image)
    if len(faces) != 1:
        raise RuntimeError(f"Expected exactly one face in {name}, found {len(faces)}")
    embedding = np.asarray(faces[0].embedding, dtype=np.float32)
    norm = float(np.linalg.norm(embedding))
    if embedding.size != 512 or not np.isfinite(embedding).all() or norm == 0:
        raise RuntimeError(f"Invalid 512-D embedding in {name}")
    return embedding / norm


def extract_views(app: FaceAnalysis, paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    originals = []
    flipped = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Unreadable selected source image: {path.name}")
        originals.append(extract_embedding(app, image, path.name))
        flipped.append(extract_embedding(app, cv2.flip(image, 1), f"flipped {path.name}"))
    return np.asarray(originals, dtype=np.float32), np.asarray(flipped, dtype=np.float32)


def split_identities(count: int) -> dict[str, list[int]]:
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(count)
    train_count = int(round(count * 0.70))
    validation_count = int(round(count * 0.15))
    return {
        "train": sorted(shuffled[:train_count].tolist()),
        "validation": sorted(shuffled[train_count:train_count + validation_count].tolist()),
        "test": sorted(shuffled[train_count + validation_count:].tolist()),
    }


def pair_features(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    difference = np.abs(left - right)
    cosine = np.sum(left * right, axis=1)
    return np.concatenate([difference, cosine[:, None]], axis=1).astype(np.float32), cosine


def make_pairs(
    identity_indices: list[int], originals: np.ndarray, flipped: np.ndarray, seed_offset: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive_pairs = [
        (identity, identity, 0, 1)
        for identity in identity_indices
    ] + [
        (identity, identity, 1, 0)
        for identity in identity_indices
    ]
    negative_candidates = [
        (left, right, left_view, right_view)
        for left, right in combinations(sorted(identity_indices), 2)
        for left_view, right_view in ((0, 0), (0, 1), (1, 0), (1, 1))
    ]
    rng = np.random.default_rng(SEED + seed_offset)
    order = rng.permutation(len(negative_candidates))
    negative_count = min(len(positive_pairs) * 3, len(negative_candidates))
    negative_pairs = [negative_candidates[index] for index in order[:negative_count]]
    pairs = positive_pairs + negative_pairs

    left = np.asarray([
        (originals if left_view == 0 else flipped)[left_identity]
        for left_identity, _, left_view, _ in pairs
    ])
    right = np.asarray([
        (originals if right_view == 0 else flipped)[right_identity]
        for _, right_identity, _, right_view in pairs
    ])
    features, cosine = pair_features(left, right)
    labels = np.asarray([0] * len(positive_pairs) + [1] * len(negative_pairs), dtype=np.int32)
    return features, labels, cosine


def metrics_from_predictions(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, object]:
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


def choose_threshold(model: RandomForestClassifier, features: np.ndarray, labels: np.ndarray) -> tuple[float, dict[str, object]]:
    probabilities = model.predict_proba(features)[:, 1]
    candidates = np.unique(np.concatenate([np.array([0.0, 1.0]), probabilities]))
    scored = []
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(np.int32)
        scored.append((
            f1_score(labels, predictions, zero_division=0),
            balanced_accuracy_score(labels, predictions),
            -float(threshold),
            float(threshold),
        ))
    threshold = max(scored)[3]
    return threshold, metrics_from_predictions(labels, probabilities, threshold)


def cosine_stats(labels: np.ndarray, cosine: np.ndarray) -> dict[str, dict[str, float]]:
    result = {}
    for label, name in ((0, "genuine"), (1, "impersonation")):
        values = cosine[labels == label]
        result[name] = {
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
        }
    return result


def main() -> None:
    for path in (MODEL_PATH, EMBEDDING_PATH, METADATA_PATH):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")

    paths = load_selected_paths()
    names = [path.name for path in paths]
    print("V2 IMPROVED TRAINING - PROTOTYPE (90 SELECTED IDENTITIES)")
    print(f"Selection manifest: {SELECTION_PATH}")
    print(f"Source directory: {SOURCE_DIR}")
    print(f"Selected identities: {len(names)}")
    print("Every selected image exists and will be checked with Buffalo_L.")

    app = load_insightface()
    originals, flipped = extract_views(app, paths)
    splits = split_identities(len(names))
    split_sets = [set(indices) for indices in splits.values()]
    if any(left & right for left, right in combinations(split_sets, 2)):
        raise RuntimeError("Identity leakage detected between splits")
    print(f"Train identities: {len(splits['train'])}")
    print(f"Validation identities: {len(splits['validation'])}")
    print(f"Test identities: {len(splits['test'])}")

    split_data = {
        split: make_pairs(indices, originals, flipped, offset)
        for offset, (split, indices) in enumerate(splits.items(), start=1)
    }
    train_features, train_labels, _ = split_data["train"]
    validation_features, validation_labels, _ = split_data["validation"]
    test_features, test_labels, test_cosine = split_data["test"]
    if train_features.shape[1] != 513:
        raise RuntimeError(f"Expected 513 pair features, found {train_features.shape[1]}")

    classifier = RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    classifier.fit(train_features, train_labels)
    threshold, validation_metrics = choose_threshold(classifier, validation_features, validation_labels)
    test_probabilities = classifier.predict_proba(test_features)[:, 1]
    test_metrics = metrics_from_predictions(test_labels, test_probabilities, threshold)
    test_cosine_statistics = cosine_stats(test_labels, test_cosine)

    pair_counts = {
        split: {
            "positive": int(np.sum(labels == 0)),
            "negative": int(np.sum(labels == 1)),
            "total": int(len(labels)),
        }
        for split, (_, labels, _) in split_data.items()
    }
    metadata = {
        "model_version": "V2 IMPROVED PROTOTYPE",
        "warning": "Prototype trained with 90 selected identities; not the final 100-identity model.",
        "random_seed": SEED,
        "identity_count": len(names),
        "train_identity_count": len(splits["train"]),
        "validation_identity_count": len(splits["validation"]),
        "test_identity_count": len(splits["test"]),
        "positive_pair_count": sum(counts["positive"] for counts in pair_counts.values()),
        "negative_pair_count": sum(counts["negative"] for counts in pair_counts.values()),
        "pair_counts_by_split": pair_counts,
        "feature_dimension": 513,
        "feature_type": "absolute_embedding_difference_plus_cosine_similarity",
        "classifier_name": "RandomForestClassifier",
        "insightface_model": "buffalo_l",
        "providers": ["CPUExecutionProvider"],
        "det_size": [640, 640],
        "selected_threshold": threshold,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "test_cosine_statistics": test_cosine_statistics,
        "selected_filenames": names,
        "split_identities": {
            split: [names[index] for index in indices]
            for split, indices in splits.items()
        },
    }
    model_package = {
        "model": classifier,
        "model_version": "V2 IMPROVED PROTOTYPE",
        "prototype_identity_count": len(names),
        "feature_type": metadata["feature_type"],
        "feature_dimension": 513,
        "classification_threshold": threshold,
        "labels": {0: "genuine", 1: "impersonation"},
        "selected_filenames": names,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_package, MODEL_PATH)
    np.savez_compressed(
        EMBEDDING_PATH,
        filenames=np.asarray(names),
        original_embeddings=originals,
        flipped_embeddings=flipped,
    )
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print()
    print("V2 IMPROVED TRAINING COMPLETE")
    print("Identities:")
    print(f"  Train: {len(splits['train'])}")
    print(f"  Validation: {len(splits['validation'])}")
    print(f"  Test: {len(splits['test'])}")
    print("Pairs:")
    print(f"  Positive: {metadata['positive_pair_count']}")
    print(f"  Negative: {metadata['negative_pair_count']}")
    print(f"  Total: {metadata['positive_pair_count'] + metadata['negative_pair_count']}")
    print(f"Validation threshold: {threshold:.6f}")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        print(f"Test {key.replace('_', '-')}: {test_metrics[key]:.6f}")
    print(f"Test confusion matrix: {test_metrics['confusion_matrix']}")
    print("Cosine similarity (held-out test pairs):")
    print(f"  Genuine: {test_cosine_statistics['genuine']}")
    print(f"  Impersonation: {test_cosine_statistics['impersonation']}")
    print(f"Model: {MODEL_PATH}")
    print(f"Embeddings: {EMBEDDING_PATH}")
    print(f"Metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()