from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "datasets" / "identity"
METADATA = DATASET_DIR / "metadata.csv"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "identity_impersonation_model.joblib"


# ============================================================
# CHECK DATASET
# ============================================================

print("=" * 60)
print("IDENTITY IMPERSONATION MODEL TRAINING")
print("=" * 60)

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR}"
    )

if not METADATA.exists():
    raise FileNotFoundError(
        f"Metadata file not found: {METADATA}"
    )

print(f"\nDataset: {DATASET_DIR}")
print(f"Metadata: {METADATA}")


# ============================================================
# LOAD METADATA
# ============================================================

df = pd.read_csv(METADATA)

print("\nMetadata columns:")
print(list(df.columns))

print("\nNumber of images:")
print(len(df))

print("\nFirst rows:")
print(df.head())


# ============================================================
# DETERMINE IMAGE PATH COLUMN
# ============================================================

possible_path_columns = [
    "image_path",
    "path",
    "file_path",
    "filename",
    "file",
    "image"
]

path_column = None

for column in possible_path_columns:
    if column in df.columns:
        path_column = column
        break

if path_column is None:
    raise ValueError(
        "Could not find image path column in metadata.csv.\n"
        f"Available columns: {list(df.columns)}"
    )

print(f"\nUsing image column: {path_column}")


# ============================================================
# DETERMINE LABEL COLUMN
# ============================================================

possible_label_columns = [
    "label",
    "class",
    "target",
    "type"
]

label_column = None

for column in possible_label_columns:
    if column in df.columns:
        label_column = column
        break

if label_column is None:
    raise ValueError(
        "Could not find label column in metadata.csv.\n"
        f"Available columns: {list(df.columns)}"
    )

print(f"Using label column: {label_column}")


# ============================================================
# IMAGE FEATURE EXTRACTION
# ============================================================

def extract_features(image_path):
    """
    Extract simple visual features from an image.

    These are baseline features for the synthetic dataset.
    Later we can replace this with a stronger deep-learning
    embedding model.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    # Resize
    image = cv2.resize(image, (128, 128))

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Normalize pixels
    gray = gray.astype(np.float32) / 255.0

    # Basic statistical features
    mean = np.mean(gray)
    std = np.std(gray)

    minimum = np.min(gray)
    maximum = np.max(gray)

    # Histogram
    histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [32],
        [0, 1]
    )

    histogram = histogram.flatten()

    # Downsampled image features
    small = cv2.resize(gray, (32, 32))
    small = small.flatten()

    features = np.concatenate([
        small,
        histogram,
        [mean],
        [std],
        [minimum],
        [maximum]
    ])

    return features


# ============================================================
# GENERATE FEATURES
# ============================================================

X = []
y = []

print("\nExtracting features...")

for index, row in df.iterrows():

    image_path = Path(str(row[path_column]))

    # Handle relative paths
    if not image_path.is_absolute():
        image_path = DATASET_DIR / image_path

    if not image_path.exists():

        # Try relative to project root
        alternative = ROOT / str(row[path_column])

        if alternative.exists():
            image_path = alternative

    if not image_path.exists():
        print(
            f"[WARNING] Image not found: {image_path}"
        )
        continue

    features = extract_features(image_path)

    if features is None:
        print(
            f"[WARNING] Could not process: {image_path}"
        )
        continue

    X.append(features)

    # --------------------------------------------------------
    # LABEL HANDLING
    # --------------------------------------------------------
    label = str(row[label_column]).lower().strip()

    # Genuine / matching identity
    if label in [
        "match",
        "genuine",
        "real",
        "same",
        "0"
    ]:
        y.append(0)

    # Impersonation / mismatching identity
    elif label in [
        "mismatch",
        "impersonation",
        "fake",
        "different",
        "1"
    ]:
        y.append(1)

    else:
        print(
            f"[WARNING] Unknown label '{label}' "
            f"at row {index}"
        )

        # Remove the corresponding feature
        X.pop()


# ============================================================
# CONVERT TO NUMPY
# ============================================================

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.int32)

print("\nFeature extraction complete.")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nClass distribution:")

unique, counts = np.unique(y, return_counts=True)

for label, count in zip(unique, counts):

    name = (
        "Genuine / Match"
        if label == 0
        else "Impersonation / Mismatch"
    )

    print(f"{name}: {count}")


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("\nCreating train/test split...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# TRAIN CLASSIFIER
# ============================================================

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    class_weight="balanced"
)

model.fit(
    X_train,
    y_train
)

print("Training complete.")


# ============================================================
# PREDICTION
# ============================================================

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]


# ============================================================
# EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n" + "=" * 60)
print("MODEL RESULTS")
print("=" * 60)

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "Genuine",
            "Impersonation"
        ],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)

if len(np.unique(y_test)) == 2:

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    print(f"\nROC-AUC: {auc:.4f}")


# ============================================================
# SAVE MODEL
# ============================================================

model_package = {
    "model": model,
    "feature_type": "baseline_visual_features",
    "labels": {
        0: "genuine",
        1: "impersonation"
    }
}

joblib.dump(
    model_package,
    MODEL_PATH
)

print("\n" + "=" * 60)
print("MODEL SAVED")
print("=" * 60)

print(MODEL_PATH)