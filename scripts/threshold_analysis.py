from pathlib import Path
import csv

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "models"
    / "tampering"
    / "evaluation_predictions.csv"
)

OUTPUT_FILE = (
    ROOT
    / "models"
    / "tampering"
    / "threshold_analysis.csv"
)


# ============================================================
# LOAD PREDICTIONS
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Evaluation predictions not found:\n{INPUT_FILE}"
    )

rows = []

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8",
    newline="",
) as file:

    reader = csv.DictReader(file)

    for row in reader:

        actual = (
            1
            if row["actual_label"].lower() == "tampered"
            else 0
        )

        probability = float(
            row["tampered_probability"]
        )

        rows.append(
            {
                "source_id": row["source_id"],
                "image_path": row["image_path"],
                "tamper_type": row["tamper_type"],
                "actual": actual,
                "probability": probability,
            }
        )


print("=" * 70)
print("TAMPERING DECISION THRESHOLD ANALYSIS")
print("=" * 70)

print()
print(f"Evaluation images : {len(rows)}")
print(f"Input file        : {INPUT_FILE}")

# ============================================================
# TEST THRESHOLDS
# ============================================================

results = []

for threshold_int in range(10, 91, 5):

    threshold = threshold_int / 100.0

    y_true = [
        row["actual"]
        for row in rows
    ]

    y_pred = [
        1
        if row["probability"] >= threshold
        else 0
        for row in rows
    ]

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    true_negative = int(cm[0][0])
    false_positive = int(cm[0][1])
    false_negative = int(cm[1][0])
    true_positive = int(cm[1][1])

    results.append(
        {
            "threshold": threshold,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        }
    )


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("THRESHOLD COMPARISON")
print("=" * 70)

print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Balanced':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<12}"
)

print("-" * 70)

for result in results:

    print(
        f"{result['threshold']:<12.2f}"
        f"{result['accuracy']:<12.4f}"
        f"{result['balanced_accuracy']:<12.4f}"
        f"{result['precision']:<12.4f}"
        f"{result['recall']:<12.4f}"
        f"{result['f1']:<12.4f}"
    )


# ============================================================
# FIND BEST THRESHOLD BY F1
# ============================================================

best_f1 = max(
    results,
    key=lambda result: result["f1"],
)

best_balanced = max(
    results,
    key=lambda result: result["balanced_accuracy"],
)


# ============================================================
# PRINT BEST RESULTS
# ============================================================

print()
print("=" * 70)
print("BEST THRESHOLD BY F1")
print("=" * 70)

print(
    f"Threshold         : "
    f"{best_f1['threshold']:.2f}"
)

print(
    f"Accuracy          : "
    f"{best_f1['accuracy']:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{best_f1['balanced_accuracy']:.4f}"
)

print(
    f"Precision         : "
    f"{best_f1['precision']:.4f}"
)

print(
    f"Recall            : "
    f"{best_f1['recall']:.4f}"
)

print(
    f"F1                : "
    f"{best_f1['f1']:.4f}"
)

print()
print(
    f"False positives   : "
    f"{best_f1['false_positive']}"
)

print(
    f"False negatives   : "
    f"{best_f1['false_negative']}"
)


print()
print("=" * 70)
print("BEST THRESHOLD BY BALANCED ACCURACY")
print("=" * 70)

print(
    f"Threshold         : "
    f"{best_balanced['threshold']:.2f}"
)

print(
    f"Accuracy          : "
    f"{best_balanced['accuracy']:.4f}"
)

print(
    f"Balanced Accuracy : "
    f"{best_balanced['balanced_accuracy']:.4f}"
)

print(
    f"Precision         : "
    f"{best_balanced['precision']:.4f}"
)

print(
    f"Recall            : "
    f"{best_balanced['recall']:.4f}"
)

print(
    f"F1                : "
    f"{best_balanced['f1']:.4f}"
)

print()
print(
    f"False positives   : "
    f"{best_balanced['false_positive']}"
)

print(
    f"False negatives   : "
    f"{best_balanced['false_negative']}"
)


# ============================================================
# ANALYZE YOUR DEMO THRESHOLDS
# ============================================================

print()
print("=" * 70)
print("DEMO PROBABILITY CHECK")
print("=" * 70)

demo_probabilities = {
    "demo_real_01.png": 0.5785,
    "demo_real_02.png": 0.6148,
    "demo_photo_tampered_01.png": 0.7466,
    "demo_deepfake_01.png": 0.7311,
    "demo_text_tampered_01.png": 0.9977,
}

for filename, probability in demo_probabilities.items():

    prediction = (
        "TAMPERED"
        if probability >= best_f1["threshold"]
        else "REAL"
    )

    print(
        f"{filename:<32}"
        f"probability={probability:.4f}   "
        f"prediction={prediction}"
    )


# ============================================================
# SAVE CSV
# ============================================================

fieldnames = [
    "threshold",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
]

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames,
    )

    writer.writeheader()

    for result in results:
        writer.writerow(result)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("THRESHOLD ANALYSIS COMPLETE")
print("=" * 70)

print()
print(f"CSV report:")
print(OUTPUT_FILE)

print()
print(
    "IMPORTANT: The threshold was analyzed using the "
    "existing held-out evaluation predictions."
)

print(
    "Do not choose a threshold based only on the five "
    "demo specimens."
)