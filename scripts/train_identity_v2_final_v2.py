#!/usr/bin/env python3
"""
Identity Impersonation Detection V2 - Final Model Training Pipeline.

Trains the final V2 identity impersonation classifier on the 100 verified distinct identities.
Strict identity-level train/validation/test split (70/15/15), 513-feature contract,
validation-only threshold selection, held-out test evaluation, and report generation.
"""

from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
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
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

EMBEDDINGS_CACHE = MODELS_DIR / "identity_v2_final_100_embeddings_v2.npz"
MODEL_OUTPUT_PATH = MODELS_DIR / "identity_impersonation_model_v2_final_100_v2.joblib"
METRICS_OUTPUT_PATH = REPORTS_DIR / "identity_v2_final_100_metrics_v2.json"
TEST_RESULTS_CSV = REPORTS_DIR / "identity_v2_final_100_test_results_v2.csv"

SEED = 42
TOTAL_IDENTITIES = 100
TRAIN_COUNT = 70
VAL_COUNT = 15
TEST_COUNT = 15


def load_cached_dataset() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    if not EMBEDDINGS_CACHE.is_file():
        raise FileNotFoundError(f"Embeddings cache not found: {EMBEDDINGS_CACHE}")

    data = np.load(EMBEDDINGS_CACHE, allow_pickle=True)
    orig_embs = data["embeddings"]
    flip_embs = data["flipped_embeddings"]
    identity_ids = [str(x) for x in data["identity_ids"]]
    filenames = [str(x) for x in data["filenames"]]

    if len(identity_ids) != TOTAL_IDENTITIES or orig_embs.shape[0] != TOTAL_IDENTITIES:
        raise RuntimeError(f"Expected {TOTAL_IDENTITIES} identities in cache, found {len(identity_ids)}")
    if orig_embs.shape[1] != 512 or flip_embs.shape[1] != 512:
        raise RuntimeError(f"Expected 512-D embeddings, found {orig_embs.shape[1]}")

    return orig_embs, flip_embs, identity_ids, filenames


def split_identities_strictly(count: int) -> dict[str, list[int]]:
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(count)

    train_indices = sorted(shuffled[:TRAIN_COUNT].tolist())
    val_indices = sorted(shuffled[TRAIN_COUNT : TRAIN_COUNT + VAL_COUNT].tolist())
    test_indices = sorted(shuffled[TRAIN_COUNT + VAL_COUNT :].tolist())

    splits = {
        "train": train_indices,
        "validation": val_indices,
        "test": test_indices,
    }

    # Strict leakage validation
    train_set, val_set, test_set = set(train_indices), set(val_indices), set(test_indices)
    if train_set & val_set or val_set & test_set or train_set & test_set:
        raise RuntimeError("Identity leakage detected between splits!")
    if len(train_set) + len(val_set) + len(test_set) != count:
        raise RuntimeError("Split counts do not sum to total identities!")

    return splits


def construct_pair_features(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct 513 features: 512 absolute differences + 1 cosine similarity."""
    abs_diff = np.abs(left - right)
    cosine = np.sum(left * right, axis=1)
    features = np.concatenate([abs_diff, cosine[:, None]], axis=1).astype(np.float32)
    return features, cosine


def build_split_pairs(
    indices: list[int],
    orig_embs: np.ndarray,
    flip_embs: np.ndarray,
    seed_offset: int,
    negative_ratio: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Build positive (genuine) and negative (impersonation) pairs within a split."""
    # Positive pairs: original <-> flipped and flipped <-> original
    pos_pairs = [(idx, idx, 0, 1) for idx in indices] + [(idx, idx, 1, 0) for idx in indices]

    # Negative pairs: all combinations between distinct identities in this split
    neg_candidates = [
        (left, right, lv, rv)
        for left, right in combinations(sorted(indices), 2)
        for lv, rv in ((0, 0), (0, 1), (1, 0), (1, 1))
    ]

    rng = np.random.default_rng(SEED + seed_offset)
    order = rng.permutation(len(neg_candidates))
    neg_count = min(len(pos_pairs) * negative_ratio, len(neg_candidates))
    neg_pairs = [neg_candidates[i] for i in order[:neg_count]]

    all_pairs = pos_pairs + neg_pairs

    left_views = [orig_embs[l] if lv == 0 else flip_embs[l] for l, _, lv, _ in all_pairs]
    right_views = [orig_embs[r] if rv == 0 else flip_embs[r] for _, r, _, rv in all_pairs]

    left_arr = np.asarray(left_views, dtype=np.float32)
    right_arr = np.asarray(right_views, dtype=np.float32)

    features, cosine = construct_pair_features(left_arr, right_arr)
    labels = np.asarray([0] * len(pos_pairs) + [1] * len(neg_pairs), dtype=np.int32)

    pair_metadata = []
    for (l, r, lv, rv), label, cos_val in zip(all_pairs, labels, cosine):
        pair_metadata.append({
            "left_identity_index": l,
            "right_identity_index": r,
            "left_view": "original" if lv == 0 else "flipped",
            "right_view": "original" if rv == 0 else "flipped",
            "label": int(label),
            "pair_type": "genuine" if label == 0 else "impersonation",
            "cosine_similarity": float(cos_val),
        })

    return features, labels, cosine, pair_metadata


def evaluate_threshold(
    model: RandomForestClassifier, features: np.ndarray, labels: np.ndarray
) -> tuple[float, dict[str, object]]:
    """Select decision threshold using ONLY validation data."""
    probabilities = model.predict_proba(features)[:, 1]
    candidates = np.unique(np.concatenate([np.array([0.0, 1.0]), probabilities]))
    scored = []
    for thresh in candidates:
        preds = (probabilities >= thresh).astype(np.int32)
        f1 = f1_score(labels, preds, zero_division=0)
        bal_acc = balanced_accuracy_score(labels, preds)
        scored.append((f1, bal_acc, -float(thresh), float(thresh)))

    best_thresh = max(scored)[3]
    val_preds = (probabilities >= best_thresh).astype(np.int32)
    metrics = {
        "accuracy": float(accuracy_score(labels, val_preds)),
        "precision": float(precision_score(labels, val_preds, zero_division=0)),
        "recall": float(recall_score(labels, val_preds, zero_division=0)),
        "f1": float(f1_score(labels, val_preds, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, val_preds)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, val_preds).tolist(),
        "selected_threshold": best_thresh,
        "sample_count": len(labels),
        "positive_count": int(np.sum(labels == 0)),
        "negative_count": int(np.sum(labels == 1)),
    }
    return best_thresh, metrics


def compute_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, object]:
    preds = (probabilities >= threshold).astype(np.int32)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
        "threshold": threshold,
        "sample_count": len(labels),
        "positive_count": int(np.sum(labels == 0)),
        "negative_count": int(np.sum(labels == 1)),
    }


def compute_cosine_stats(labels: np.ndarray, cosine: np.ndarray) -> dict[str, dict[str, float]]:
    stats = {}
    for lbl, name in ((0, "genuine"), (1, "impersonation")):
        vals = cosine[labels == lbl]
        stats[name] = {
            "minimum": float(np.min(vals)),
            "maximum": float(np.max(vals)),
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "std": float(np.std(vals)),
        }
    return stats


def main():
    print("=" * 80)
    print("IDENTITY IMPERSONATION V2 - FINAL MODEL TRAINING (100 IDENTITIES)")
    print("=" * 80)

    # Safety checks
    if MODEL_OUTPUT_PATH.exists():
        print(f"Notice: Overwriting final V2 candidate model: {MODEL_OUTPUT_PATH}")

    orig_embs, flip_embs, identity_ids, filenames = load_cached_dataset()
    print(f"Loaded {len(identity_ids)} cached identities.")

    # Step 1: Split identities
    splits = split_identities_strictly(len(identity_ids))
    print(f"Identity Split: Train={len(splits['train'])}, Val={len(splits['validation'])}, Test={len(splits['test'])}")

    # Step 2: Build pairs
    train_feat, train_lbl, train_cos, train_meta = build_split_pairs(
        splits["train"], orig_embs, flip_embs, seed_offset=1
    )
    val_feat, val_lbl, val_cos, val_meta = build_split_pairs(
        splits["validation"], orig_embs, flip_embs, seed_offset=2
    )
    test_feat, test_lbl, test_cos, test_meta = build_split_pairs(
        splits["test"], orig_embs, flip_embs, seed_offset=3
    )

    print(f"Pairs generated:")
    print(f"  Train: {len(train_lbl)} (Genuine: {np.sum(train_lbl==0)}, Impersonation: {np.sum(train_lbl==1)})")
    print(f"  Validation: {len(val_lbl)} (Genuine: {np.sum(val_lbl==0)}, Impersonation: {np.sum(val_lbl==1)})")
    print(f"  Test: {len(test_lbl)} (Genuine: {np.sum(test_lbl==0)}, Impersonation: {np.sum(test_lbl==1)})")

    if train_feat.shape[1] != 513:
        raise RuntimeError(f"Expected 513 features, got {train_feat.shape[1]}")

    # Step 3: Train Classifier
    print("\nTraining RandomForestClassifier (500 estimators, balanced)...")
    clf = RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    clf.fit(train_feat, train_lbl)
    print("Classifier training complete.")

    # Step 4: Validation Threshold Selection
    threshold, val_metrics = evaluate_threshold(clf, val_feat, val_lbl)
    print(f"\nValidation Selected Threshold: {threshold:.6f}")
    print(f"Validation F1: {val_metrics['f1']:.4f}, Accuracy: {val_metrics['accuracy']:.4f}, ROC-AUC: {val_metrics['roc_auc']:.4f}")

    # Step 5: Test Evaluation on Held-Out Identities
    print("\nEvaluating on Held-Out Test Identities (15 identities)...")
    test_probs = clf.predict_proba(test_feat)[:, 1]
    test_metrics = compute_metrics(test_lbl, test_probs, threshold)
    test_cosine_stats = compute_cosine_stats(test_lbl, test_cos)

    print(f"Test Accuracy:  {test_metrics['accuracy']:.6f}")
    print(f"Test Precision: {test_metrics['precision']:.6f}")
    print(f"Test Recall:    {test_metrics['recall']:.6f}")
    print(f"Test F1 Score:  {test_metrics['f1']:.6f}")
    print(f"Test ROC-AUC:   {test_metrics['roc_auc']:.6f}")
    print(f"Test Confusion Matrix: {test_metrics['confusion_matrix']}")
    print(f"Test Cosine Distributions:")
    print(f"  Genuine: {test_cosine_stats['genuine']}")
    print(f"  Impersonation: {test_cosine_stats['impersonation']}")

    # Step 6: Save Model Artifact
    model_package = {
        "model": clf,
        "model_version": "V2_FINAL_100_V2",
        "model_name": "identity_impersonation_model_v2_final_100_v2",
        "identity_count": TOTAL_IDENTITIES,
        "feature_dimension": 513,
        "feature_type": "512_abs_diff_plus_1_cosine_similarity",
        "classification_threshold": threshold,
        "labels": {0: "genuine", 1: "impersonation"},
        "identity_ids": identity_ids,
        "filenames": filenames,
        "split_identities": {
            split: [identity_ids[idx] for idx in indices]
            for split, indices in splits.items()
        },
        "insightface_model": "buffalo_l",
    }
    joblib.dump(model_package, MODEL_OUTPUT_PATH)
    print(f"\nSaved final model package to: {MODEL_OUTPUT_PATH}")

    # Step 7: Save Test Results CSV
    test_rows = []
    test_preds = (test_probs >= threshold).astype(np.int32)
    for meta, prob, pred in zip(test_meta, test_probs, test_preds):
        test_rows.append({
            "left_identity_id": identity_ids[meta["left_identity_index"]],
            "right_identity_id": identity_ids[meta["right_identity_index"]],
            "left_filename": filenames[meta["left_identity_index"]],
            "right_filename": filenames[meta["right_identity_index"]],
            "left_view": meta["left_view"],
            "right_view": meta["right_view"],
            "true_label": meta["label"],
            "pair_type": meta["pair_type"],
            "cosine_similarity": f"{meta['cosine_similarity']:.6f}",
            "impersonation_probability": f"{prob:.6f}",
            "threshold": f"{threshold:.6f}",
            "prediction": "impersonation" if pred == 1 else "genuine",
            "correct": "TRUE" if pred == meta["label"] else "FALSE",
        })

    with TEST_RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(test_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(test_rows)
    print(f"Saved test predictions CSV to: {TEST_RESULTS_CSV}")

    # Step 8: Save Metrics JSON
    metrics_payload = {
        "model_version": "V2_FINAL_100_V2",
        "random_seed": SEED,
        "total_identities": TOTAL_IDENTITIES,
        "train_identities": len(splits["train"]),
        "val_identities": len(splits["validation"]),
        "test_identities": len(splits["test"]),
        "feature_dimension": 513,
        "validation_selected_threshold": threshold,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_cosine_stats": test_cosine_stats,
        "pair_counts": {
            "train": {"total": len(train_lbl), "positive": int(np.sum(train_lbl == 0)), "negative": int(np.sum(train_lbl == 1))},
            "validation": {"total": len(val_lbl), "positive": int(np.sum(val_lbl == 0)), "negative": int(np.sum(val_lbl == 1))},
            "test": {"total": len(test_lbl), "positive": int(np.sum(test_lbl == 0)), "negative": int(np.sum(test_lbl == 1))},
        },
        "split_identities": model_package["split_identities"],
    }
    METRICS_OUTPUT_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved metrics JSON to: {METRICS_OUTPUT_PATH}")

    print("\n" + "=" * 80)
    print("V2 FINAL MODEL TRAINING & TEST EVALUATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
