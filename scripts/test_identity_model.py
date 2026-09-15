from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import joblib
import sys


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT
    / "models"
    / "identity_impersonation_model.joblib"
)

METADATA_PATH = (
    ROOT
    / "datasets"
    / "identity"
    / "metadata.csv"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("IDENTITY IMPERSONATION TEST")
print("=" * 60)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )

model_package = joblib.load(MODEL_PATH)

model = model_package["model"]

print("\nModel loaded successfully.")


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Could not read image:\n{image_path}"
        )

    image = cv2.resize(
        image,
        (128, 128)
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = (
        gray.astype(np.float32)
        / 255.0
    )

    mean = np.mean(gray)
    std = np.std(gray)

    minimum = np.min(gray)
    maximum = np.max(gray)

    histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [32],
        [0, 1]
    )

    histogram = histogram.flatten()

    small = cv2.resize(
        gray,
        (32, 32)
    )

    small = small.flatten()

    features = np.concatenate([
        small,
        histogram,
        [
            mean,
            std,
            minimum,
            maximum
        ]
    ])

    return features.reshape(1, -1)


# ============================================================
# PREDICT
# ============================================================

def predict(image_path):

    features = extract_features(
        image_path
    )

    prediction = model.predict(
        features
    )[0]

    probabilities = model.predict_proba(
        features
    )[0]

    genuine_probability = probabilities[0]
    impersonation_probability = probabilities[1]

    if prediction == 0:
        result = "GENUINE / MATCH"
        confidence = genuine_probability
    else:
        result = "IMPERSONATION / MISMATCH"
        confidence = impersonation_probability

    return (
        result,
        confidence,
        genuine_probability,
        impersonation_probability
    )


# ============================================================
# TEST USING PERSON ID
# ============================================================

if len(sys.argv) < 2:

    print("\nUsage:")

    print(
        "python scripts/test_identity_model.py "
        "<person_id>"
    )

    print("\nExamples:")

    print(
        "python scripts/test_identity_model.py person_0001"
    )

    print(
        "python scripts/test_identity_model.py person_0002"
    )

    sys.exit(1)


person_id = sys.argv[1]


# ============================================================
# LOAD METADATA
# ============================================================

if not METADATA_PATH.exists():

    raise FileNotFoundError(
        f"Metadata not found:\n{METADATA_PATH}"
    )

df = pd.read_csv(
    METADATA_PATH
)

person_rows = df[
    df["identity_id"] == person_id
]

if person_rows.empty:

    print(
        f"\nPerson not found: {person_id}"
    )

    sys.exit(1)


# ============================================================
# FIND REFERENCE
# ============================================================

reference_rows = person_rows[
    person_rows["image_type"] == "reference"
]

if reference_rows.empty:

    raise ValueError(
        f"No reference image found for {person_id}"
    )

reference_path = (
    ROOT
    / reference_rows.iloc[0]["image_path"]
)

print(f"\nIdentity: {person_id}")

print(
    f"Reference image:\n"
    f"{reference_path}"
)


# ============================================================
# FIND GENUINE IMAGE
# ============================================================

genuine_rows = person_rows[
    person_rows["label"] == "match"
]

if not genuine_rows.empty:

    genuine_path = (
        ROOT
        / genuine_rows.iloc[0]["image_path"]
    )

    print(
        "\nTesting genuine image..."
    )

    result = predict(
        genuine_path
    )

    print("\n" + "-" * 60)

    print(
        f"Image: {genuine_path.name}"
    )

    print(
        f"Prediction: {result[0]}"
    )

    print(
        f"Confidence: {result[1] * 100:.2f}%"
    )

    print(
        f"Genuine probability: "
        f"{result[2] * 100:.2f}%"
    )

    print(
        f"Impersonation probability: "
        f"{result[3] * 100:.2f}%"
    )


# ============================================================
# FIND IMPERSONATED IMAGE
# ============================================================

impersonated_rows = person_rows[
    person_rows["label"] == "mismatch"
]

if not impersonated_rows.empty:

    impersonated_path = (
        ROOT
        / impersonated_rows.iloc[0]["image_path"]
    )

    print(
        "\nTesting impersonated image..."
    )

    result = predict(
        impersonated_path
    )

    print("\n" + "-" * 60)

    print(
        f"Image: {impersonated_path.name}"
    )

    print(
        f"Prediction: {result[0]}"
    )

    print(
        f"Confidence: {result[1] * 100:.2f}%"
    )

    print(
        f"Genuine probability: "
        f"{result[2] * 100:.2f}%"
    )

    print(
        f"Impersonation probability: "
        f"{result[3] * 100:.2f}%"
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)
print("TEST COMPLETE")
print("=" * 60)