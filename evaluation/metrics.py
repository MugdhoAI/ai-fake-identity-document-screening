"""Shared classification metrics for the identity and deepfake evaluation harness.

All functions take plain Python label lists (or anything iterable, such as a
numpy array) so they can be used and tested without torch, pandas or scikit-learn.

Positive label convention: the manipulation class is ``1`` (tampered document or
manipulated face). ``0`` is the genuine class.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0


def _as_labels(values: Iterable[Any]) -> list[int]:
    labels = [int(value) for value in values]
    for label in labels:
        if label not in (NEGATIVE_LABEL, POSITIVE_LABEL):
            raise ValueError(f"labels must be 0 or 1, got {label}")
    return labels


def _check_same_length(y_true: Sequence[int], y_pred: Sequence[int]) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred must have the same length, got {len(y_true)} and {len(y_pred)}"
        )
    if not y_true:
        raise ValueError("at least one label is required")


def confusion_matrix(y_true: Iterable[Any], y_pred: Iterable[Any]) -> dict[str, int]:
    """Binary confusion matrix with explicit cell names.

    ``tn`` genuine predicted genuine, ``fp`` genuine predicted manipulated,
    ``fn`` manipulated predicted genuine, ``tp`` manipulated predicted manipulated.
    """
    true = _as_labels(y_true)
    pred = _as_labels(y_pred)
    _check_same_length(true, pred)

    tn = fp = fn = tp = 0
    for actual, guessed in zip(true, pred):
        if actual == POSITIVE_LABEL:
            if guessed == POSITIVE_LABEL:
                tp += 1
            else:
                fn += 1
        else:
            if guessed == POSITIVE_LABEL:
                fp += 1
            else:
                tn += 1
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def accuracy(y_true: Iterable[Any], y_pred: Iterable[Any]) -> float:
    """Fraction of labels predicted correctly."""
    true = _as_labels(y_true)
    pred = _as_labels(y_pred)
    _check_same_length(true, pred)

    correct = sum(1 for actual, guessed in zip(true, pred) if actual == guessed)
    return correct / len(true)


def precision(y_true: Iterable[Any], y_pred: Iterable[Any]) -> float:
    """TP / (TP + FP). Zero when nothing is predicted manipulated."""
    cells = confusion_matrix(y_true, y_pred)
    denominator = cells["tp"] + cells["fp"]
    if denominator == 0:
        return 0.0
    return cells["tp"] / denominator


def recall(y_true: Iterable[Any], y_pred: Iterable[Any]) -> float:
    """TP / (TP + FN). Zero when there is no manipulated example."""
    cells = confusion_matrix(y_true, y_pred)
    denominator = cells["tp"] + cells["fn"]
    if denominator == 0:
        return 0.0
    return cells["tp"] / denominator


def f1_score(y_true: Iterable[Any], y_pred: Iterable[Any]) -> float:
    """Harmonic mean of precision and recall. Zero when either is zero."""
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def roc_auc(y_true: Iterable[Any], y_scores: Iterable[float]) -> float | None:
    """ROC AUC for the positive label, computed by rank (Mann-Whitney U).

    Ties share their average rank. Returns ``None`` when only one class is
    present, because the AUC is undefined then.
    """
    true = _as_labels(y_true)
    scores = [float(score) for score in y_scores]
    _check_same_length(true, scores)

    positives = sum(1 for label in true if label == POSITIVE_LABEL)
    negatives = len(true) - positives
    if positives == 0 or negatives == 0:
        return None

    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[position]]:
            end += 1
        average_rank = (position + end + 2) / 2  # 1-based ranks
        for index in order[position : end + 1]:
            ranks[index] = average_rank
        position = end + 1

    positive_rank_sum = sum(rank for rank, label in zip(ranks, true) if label == POSITIVE_LABEL)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def classification_metrics(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    y_scores: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Bundle the metrics used by the evaluation entry points."""
    true = _as_labels(y_true)
    pred = _as_labels(y_pred)
    metrics = {
        "accuracy": accuracy(true, pred),
        "precision": precision(true, pred),
        "recall": recall(true, pred),
        "f1": f1_score(true, pred),
        "confusion_matrix": confusion_matrix(true, pred),
        "support": {
            "total": len(true),
            "genuine": sum(1 for label in true if label == NEGATIVE_LABEL),
            "manipulated": sum(1 for label in true if label == POSITIVE_LABEL),
        },
    }
    metrics["roc_auc"] = roc_auc(true, y_scores) if y_scores is not None else None
    return metrics
