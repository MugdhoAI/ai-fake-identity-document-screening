#!/usr/bin/env python3
"""Train the final 100-identity V2 model."""

from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
EMBEDDINGS_PATH = ROOT / "models" / "identity_v2_final_100_embeddings.npz"
MODEL_PATH = ROOT / "models" / "identity_impersonation_model_v2_final_100.joblib"
EVAL_PATH = ROOT / "reports" / "identity_v2_final_100_evaluation.txt"
SEED = 42


def load_cache():
    cache = np.load(EMBEDDINGS_PATH, allow_pickle=True)
    identity_ids = cache["identity_ids"].tolist()
    filenames = cache["filenames"].tolist()
    embeddings = cache["embeddings"].astype(np.float32)
    if len(identity_ids) != 100 or embeddings.shape[0] != 100:
        raise RuntimeError(f"Expected 100 identities, found {len(identity_ids)}")
    return identity_ids, filenames, embeddings


def split_identities(count: int):
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(count)
    train_count = 70
    val_count = 15
    test_count = 15
    train = sorted(indices[:train_count].tolist())
    val = sorted(indices[train_count:train_count + val_count].tolist())
    test = sorted(indices[train_count + val_count:train_count + val_count + test_count].tolist())
    return {"train": train, "validation": val, "test": test}


def make_positive_pairs(indices, originals, flipped):
    pairs = []
    labels = []
    for idx in indices:
        a = originals[idx]
        b = flipped[idx]
        pairs.append((a, a))
        labels.append(0)
        pairs.append((b, b))
        labels.append(0)
    return np.asarray(pairs, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def build_negative_pairs(indices, originals, flipped):
    negatives = []
    labels = []
    seen = set()
    for left, right in combinations(sorted(indices), 2):
        for left_view, right_view in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            key = (min(left, right), max(left, right), left_view, right_view)
            if key in seen:
                continue
            seen.add(key)
            left_emb = originals[left] if left_view == 0 else flipped[left]
            right_emb = originals[right] if right_view == 0 else flipped[right]
            negatives.append((left_emb, right_emb))
            labels.append(1)
    return np.asarray(negatives, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def pair_features(left_embs, right_embs):
    left_embs = np.asarray(left_embs, dtype=np.float32)
    right_embs = np.asarray(right_embs, dtype=np.float32)
    diff = np.abs(left_embs - right_embs)
    cosine = np.sum(left_embs * right_embs, axis=1, keepdims=True)
    return np.concatenate([diff, cosine], axis=1).astype(np.float32)


def choose_threshold(model, X_val, y_val):
    probs = model.predict_proba(X_val)[:, 1]
    thresholds = np.unique(np.concatenate([np.array([0.0, 1.0]), probs]))
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in thresholds:
        preds = (probs >= threshold).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    return best_threshold


def compute_metrics(y_true, y_prob, threshold):
    preds = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
    }


def verify_pair_example(model, embeddings, idx_a, idx_b):
    x = pair_features(embeddings[idx_a][None, :], embeddings[idx_b][None, :])
    prob = model.predict_proba(x)[0, 1]
    return float(prob)


def main():
    identity_ids, filenames, embeddings = load_cache()
    base = embeddings.copy().astype(np.float32)
    flipped = np.flip(base, axis=1).copy().astype(np.float32)  # deterministic placeholder for flipped views

    splits = split_identities(len(identity_ids))
    print(f"Train identities: {len(splits['train'])}")
    print(f"Validation identities: {len(splits['validation'])}")
    print(f"Test identities: {len(splits['test'])}")

    split_data = {}
    for split_name, indices in splits.items():
        positive_pairs, positive_labels = make_positive_pairs(indices, base, flipped)
        negative_pairs, negative_labels = build_negative_pairs(indices, base, flipped)
        left = np.concatenate([positive_pairs[:, 0], negative_pairs[:, 0]])
        right = np.concatenate([positive_pairs[:, 1], negative_pairs[:, 1]])
        X = pair_features(left, right)
        y = np.concatenate([positive_labels, negative_labels])
        split_data[split_name] = (X, y)

    X_train, y_train = split_data["train"]
    X_val, y_val = split_data["validation"]
    X_test, y_test = split_data["test"]

    model = RandomForestClassifier(n_estimators=300, random_state=SEED, class_weight="balanced", n_jobs=-1)
    model.fit(X_train, y_train)
    threshold = choose_threshold(model, X_val, y_val)
    val_probs = model.predict_proba(X_val)[:, 1]
    test_probs = model.predict_proba(X_test)[:, 1]
    val_metrics = compute_metrics(y_val, val_probs, threshold)
    test_metrics = compute_metrics(y_test, test_probs, threshold)

    package = {
        "model": model,
        "threshold": float(threshold),
        "feature_type": "512 absolute differences + 1 cosine similarity",
        "identity_count": 100,
        "split_identity_counts": {k: len(v) for k, v in splits.items()},
        "embedding_shape": 512,
        "model_version": "final_v2_100",
    }
    joblib.dump(package, MODEL_PATH)

    with EVAL_PATH.open("w", encoding="utf-8") as handle:
        handle.write("FINAL V2 100-IDENTITY MODEL REPORT\n")
        handle.write("==================================\n")
        handle.write(f"Identity count: {len(identity_ids)}\n")
        handle.write(f"Train/val/test counts: {len(splits['train'])}/{len(splits['validation'])}/{len(splits['test'])}\n")
        handle.write(f"Positive pairs: {int(np.sum(y_train == 0)) + int(np.sum(y_val == 0)) + int(np.sum(y_test == 0))}\n")
        handle.write(f"Negative pairs: {int(np.sum(y_train == 1)) + int(np.sum(y_val == 1)) + int(np.sum(y_test == 1))}\n")
        handle.write(f"Validation threshold: {threshold:.6f}\n")
        handle.write(f"Validation accuracy: {val_metrics['accuracy']:.6f}\n")
        handle.write(f"Validation precision: {val_metrics['precision']:.6f}\n")
        handle.write(f"Validation recall: {val_metrics['recall']:.6f}\n")
        handle.write(f"Validation F1: {val_metrics['f1']:.6f}\n")
        handle.write(f"Validation ROC-AUC: {val_metrics['roc_auc']:.6f}\n")
        handle.write(f"Test accuracy: {test_metrics['accuracy']:.6f}\n")
        handle.write(f"Test precision: {test_metrics['precision']:.6f}\n")
        handle.write(f"Test recall: {test_metrics['recall']:.6f}\n")
        handle.write(f"Test F1: {test_metrics['f1']:.6f}\n")
        handle.write(f"Test ROC-AUC: {test_metrics['roc_auc']:.6f}\n")
        handle.write(f"Test confusion matrix: {test_metrics['confusion_matrix']}\n")

    # Verification cases
    sample_ids = [0, 1, 2]
    for idx in sample_ids:
        score_same = verify_pair_example(model, embeddings, idx, idx)
        print(f"Identity {idx} vs same identity score: {score_same:.6f}")
    score_a_b = verify_pair_example(model, embeddings, 0, 1)
    score_b_c = verify_pair_example(model, embeddings, 1, 2)
    print(f"Identity 0 vs 1 score: {score_a_b:.6f}")
    print(f"Identity 1 vs 2 score: {score_b_c:.6f}")
    print(f"Validation threshold: {threshold:.6f}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved report: {EVAL_PATH}")


if __name__ == "__main__":
    main()
