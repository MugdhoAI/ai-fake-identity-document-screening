import pytest

from evaluation.metrics import (
    accuracy,
    classification_metrics,
    confusion_matrix,
    f1_score,
    precision,
    recall,
    roc_auc,
)

# Hand-computed example:
#   y_true = [1, 0, 1, 1, 0, 0]
#   y_pred = [1, 0, 1, 0, 1, 0]
#   tp=2 (items 0, 2), fn=1 (item 3), fp=1 (item 4), tn=2 (items 1, 5)
Y_TRUE = [1, 0, 1, 1, 0, 0]
Y_PRED = [1, 0, 1, 0, 1, 0]


def test_confusion_matrix_hand_counted():
    assert confusion_matrix(Y_TRUE, Y_PRED) == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}


def test_accuracy_hand_counted():
    # four of six are correct
    assert accuracy(Y_TRUE, Y_PRED) == pytest.approx(4 / 6)


def test_precision_hand_counted():
    # tp / (tp + fp) = 2 / 3
    assert precision(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)


def test_recall_hand_counted():
    # tp / (tp + fn) = 2 / 3
    assert recall(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)


def test_f1_hand_counted():
    # 2 * (2/3) * (2/3) / ((2/3) + (2/3)) = 2/3
    assert f1_score(Y_TRUE, Y_PRED) == pytest.approx(2 / 3)


def test_perfect_prediction():
    assert accuracy([1, 0, 1], [1, 0, 1]) == 1.0
    assert precision([1, 0, 1], [1, 0, 1]) == 1.0
    assert recall([1, 0, 1], [1, 0, 1]) == 1.0
    assert f1_score([1, 0, 1], [1, 0, 1]) == 1.0


def test_all_wrong_prediction():
    assert accuracy([1, 0, 1, 0], [0, 1, 0, 1]) == 0.0
    assert precision([1, 0, 1, 0], [0, 1, 0, 1]) == 0.0
    assert recall([1, 0, 1, 0], [0, 1, 0, 1]) == 0.0
    assert f1_score([1, 0, 1, 0], [0, 1, 0, 1]) == 0.0


def test_no_positive_predictions_returns_zero():
    assert precision([1, 0, 1], [0, 0, 0]) == 0.0
    assert f1_score([1, 0, 1], [0, 0, 0]) == 0.0


def test_no_positive_labels_returns_zero_recall():
    assert recall([0, 0, 0], [1, 0, 1]) == 0.0


def test_roc_auc_perfect_ranking():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)


def test_roc_auc_worst_ranking():
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)


def test_roc_auc_with_ties():
    # positives at 0.5, 0.5; negatives at 0.5, 0.1 -> pairs: 0.5>0.1 (x2),
    # 0.5==0.5 counts 0.5 (x2) -> (2 + 1) / 4 = 0.75
    assert roc_auc([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.1]) == pytest.approx(0.75)


def test_roc_auc_single_class_is_undefined():
    assert roc_auc([1, 1, 1], [0.2, 0.3, 0.4]) is None


def test_rejects_bad_labels():
    with pytest.raises(ValueError):
        accuracy([2, 0], [1, 0])


def test_rejects_length_mismatch():
    with pytest.raises(ValueError):
        accuracy([1, 0], [1])


def test_rejects_empty_input():
    with pytest.raises(ValueError):
        precision([], [])


def test_classification_metrics_bundle():
    bundle = classification_metrics(Y_TRUE, Y_PRED, [0.9, 0.1, 0.8, 0.4, 0.6, 0.2])
    assert bundle["accuracy"] == pytest.approx(4 / 6)
    assert bundle["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert bundle["support"] == {"total": 6, "genuine": 3, "manipulated": 3}
    # ranking: positives 0.9, 0.8, 0.4; negatives 0.1, 0.6, 0.2
    # pairs won by positives: 0.9 beats all 3, 0.8 beats all 3, 0.4 beats 0.1 and 0.2
    assert bundle["roc_auc"] == pytest.approx(8 / 9)


def test_classification_metrics_without_scores_has_no_auc():
    assert classification_metrics(Y_TRUE, Y_PRED)["roc_auc"] is None
