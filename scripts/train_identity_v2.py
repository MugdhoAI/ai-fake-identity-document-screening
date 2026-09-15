from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import joblib

from insightface.app import FaceAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "datasets" / "identity"
METADATA_PATH = DATASET_DIR / "metadata.csv"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "identity_impersonation_v2.joblib"


# ============================================================
# START
# ============================================================

print("=" * 70)
print("IDENTITY IMPERSONATION MODEL V2")
print("FACE EMBEDDING + IDENTITY VERIFICATION")
print("=" * 70)

print("\nProject root:")
print(ROOT)

print("\nDataset:")
print(DATASET_DIR)

print("\nMetadata:")
print(METADATA_PATH)


# ============================================================
# CHECK FILES
# ============================================================

if not METADATA_PATH.exists():
    raise FileNotFoundError(
        f"metadata.csv not found:\n{METADATA_PATH}"
    )


# ============================================================
# LOAD METADATA
# ============================================================

df = pd.read_csv(METADATA_PATH)

print("\nMetadata loaded successfully.")

print("Total rows:", len(df))

print("\nColumns:")
print(list(df.columns))

print("\nImage types:")
print(df["image_type"].value_counts())

print("\nLabels:")
print(df["label"].value_counts())


# ============================================================
# RESOLVE IMAGE PATH
# ============================================================

def resolve_image_path(path_string):

    path_string = str(path_string).strip()

    # Convert Windows separators
    path_string = path_string.replace("\\", "/")

    path = Path(path_string)

    # If absolute
    if path.is_absolute():
        return path

    # Metadata paths are relative to project root
    candidate = ROOT / path

    return candidate


# ============================================================
# CHECK SAMPLE PATHS
# ============================================================

print("\n" + "=" * 70)
print("CHECKING IMAGE PATHS")
print("=" * 70)

for _, row in df.head(6).iterrows():

    image_path = resolve_image_path(
        row["image_path"]
    )

    print(
        f"\n{row['identity_id']} "
        f"| {row['image_type']} "
        f"| {row['label']}"
    )

    print("Path:")
    print(image_path)

    print(
        "Exists:",
        image_path.exists()
    )


# ============================================================
# LOAD INSIGHTFACE
# ============================================================

print("\n" + "=" * 70)
print("LOADING INSIGHTFACE")
print("=" * 70)

app = FaceAnalysis(
    name="buffalo_l",
    providers=[
        "CPUExecutionProvider"
    ],
)

app.prepare(
    ctx_id=0,
    det_size=(1280, 1280),
)

print(
    "InsightFace loaded successfully."
)


# ============================================================
# FACE EMBEDDING
# ============================================================

def get_embedding(image_path):

    image = cv2.imread(
        str(image_path)
    )

    if image is None:

        print(
            "\n[WARNING] Could not read:"
        )

        print(image_path)

        return None


    # --------------------------------------------------------
    # Create several image versions
    # --------------------------------------------------------

    versions = []

    # Version 1: Original
    versions.append(
        image
    )


    # Version 2: Upscaled
    upscaled = cv2.resize(
        image,
        None,
        fx=2.0,
        fy=2.0,
        interpolation=cv2.INTER_CUBIC,
    )

    versions.append(
        upscaled
    )


    # Version 3: CLAHE enhancement
    lab = cv2.cvtColor(
        upscaled,
        cv2.COLOR_BGR2LAB,
    )

    l, a, b = cv2.split(
        lab
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    l = clahe.apply(l)

    enhanced = cv2.cvtColor(
        cv2.merge(
            [l, a, b]
        ),
        cv2.COLOR_LAB2BGR,
    )

    versions.append(
        enhanced
    )


    # --------------------------------------------------------
    # Face detection
    # --------------------------------------------------------

    for version in versions:

        faces = app.get(
            version
        )

        if len(faces) == 0:
            continue


        # Select largest face
        face = max(
            faces,
            key=lambda f:
            (
                f.bbox[2] - f.bbox[0]
            )
            *
            (
                f.bbox[3] - f.bbox[1]
            )
        )


        # Get embedding
        embedding = (
            face.embedding
            .astype(np.float32)
        )


        # Normalize
        norm = np.linalg.norm(
            embedding
        )

        if norm == 0:
            continue

        embedding = (
            embedding / norm
        )

        return embedding


    print(
        "\n[WARNING] No face detected:"
    )

    print(image_path)

    return None


# ============================================================
# EXTRACT REFERENCE EMBEDDINGS
# ============================================================

print("\n" + "=" * 70)
print("EXTRACTING REFERENCE EMBEDDINGS")
print("=" * 70)


reference_embeddings = {}


reference_rows = df[
    df["image_type"] == "reference"
]


print(
    "Reference images:",
    len(reference_rows)
)


for index, row in reference_rows.iterrows():

    identity_id = row[
        "identity_id"
    ]

    image_path = resolve_image_path(
        row["image_path"]
    )


    if not image_path.exists():

        print(
            "\n[WARNING] Missing reference:"
        )

        print(image_path)

        continue


    embedding = get_embedding(
        image_path
    )


    if embedding is not None:

        reference_embeddings[
            identity_id
        ] = embedding


print(
    "\nValid reference embeddings:",
    len(reference_embeddings)
)


# ============================================================
# STOP IF NO FACES
# ============================================================

if len(reference_embeddings) == 0:

    raise RuntimeError(
        """
No reference faces were detected.

The files exist, but InsightFace cannot find
faces inside the synthetic reference images.

Do NOT continue training.

We need to fix the generated reference images
before building the face-embedding model.
"""
    )


# ============================================================
# CREATE PAIRS
# ============================================================

print("\n" + "=" * 70)
print("CREATING IDENTITY PAIRS")
print("=" * 70)


X = []
y = []
groups = []


document_rows = df[
    df["image_type"] == "document"
]


print(
    "Document images:",
    len(document_rows)
)


for index, row in document_rows.iterrows():

    identity_id = row[
        "identity_id"
    ]


    # Reference must exist
    if identity_id not in reference_embeddings:
        continue


    reference_embedding = (
        reference_embeddings[
            identity_id
        ]
    )


    # Resolve document path
    document_path = resolve_image_path(
        row["image_path"]
    )


    if not document_path.exists():

        print(
            "\n[WARNING] Missing document:"
        )

        print(document_path)

        continue


    # Extract presented face
    document_embedding = get_embedding(
        document_path
    )


    if document_embedding is None:
        continue


    # ========================================================
    # PAIR FEATURES
    # ========================================================

    difference = np.abs(
        reference_embedding
        -
        document_embedding
    )


    product = (
        reference_embedding
        *
        document_embedding
    )


    cosine_similarity = float(
        np.dot(
            reference_embedding,
            document_embedding
        )
    )


    euclidean_distance = float(
        np.linalg.norm(
            reference_embedding
            -
            document_embedding
        )
    )


    features = np.concatenate(
        [
            difference,
            product,
            [
                cosine_similarity,
                euclidean_distance,
            ],
        ]
    )


    # ========================================================
    # LABEL
    # ========================================================

    label = str(
        row["label"]
    ).strip().lower()


    if label == "match":

        target = 0


    elif label == "mismatch":

        target = 1


    else:

        continue


    X.append(
        features
    )

    y.append(
        target
    )

    groups.append(
        identity_id
    )


# ============================================================
# CONVERT TO NUMPY
# ============================================================

print("\n" + "=" * 70)
print("PAIR GENERATION COMPLETE")
print("=" * 70)


print(
    "Total pairs:",
    len(X)
)


if len(X) == 0:

    raise RuntimeError(
        """
No identity pairs were created.

This usually means faces could not be detected
in the document images.
"""
    )


X = np.asarray(
    X,
    dtype=np.float32
)


y = np.asarray(
    y,
    dtype=np.int32
)


groups = np.asarray(
    groups
)


print(
    "Feature shape:",
    X.shape
)


print(
    "Genuine pairs:",
    np.sum(y == 0)
)


print(
    "Impersonation pairs:",
    np.sum(y == 1)
)


# ============================================================
# TRAIN / TEST SPLIT BY IDENTITY
# ============================================================

print(
    "\nSplitting by identity..."
)


splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)


train_idx, test_idx = next(
    splitter.split(
        X,
        y,
        groups,
    )
)


X_train = X[
    train_idx
]


X_test = X[
    test_idx
]


y_train = y[
    train_idx
]


y_test = y[
    test_idx
]


print(
    "Training pairs:",
    len(X_train)
)


print(
    "Testing pairs:",
    len(X_test)
)


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "TRAINING V2 MODEL"
)

print(
    "=" * 70
)


model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
)


model.fit(
    X_train,
    y_train,
)


print(
    "Training complete."
)


# ============================================================
# PREDICTIONS
# ============================================================

predictions = model.predict(
    X_test
)


probabilities = model.predict_proba(
    X_test
)[:, 1]


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)


precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)


recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)


f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)


try:

    auc = roc_auc_score(
        y_test,
        probabilities
    )

except ValueError:

    auc = 0.0


# ============================================================
# RESULTS
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "V2 MODEL RESULTS"
)

print(
    "=" * 70
)


print(
    f"\nAccuracy : {accuracy:.4f}"
)


print(
    f"Precision: {precision:.4f}"
)


print(
    f"Recall   : {recall:.4f}"
)


print(
    f"F1 Score : {f1:.4f}"
)


print(
    f"ROC-AUC  : {auc:.4f}"
)


print(
    "\nConfusion Matrix:"
)


print(
    confusion_matrix(
        y_test,
        predictions,
    )
)


print(
    "\nClassification Report:"
)


print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "Genuine",
            "Impersonation",
        ],
        zero_division=0,
    )
)


# ============================================================
# SAVE MODEL
# ============================================================

model_package = {

    "model": model,

    "model_version": "V2",

    "feature_type":
        "face_embedding_pair_features",

    "labels": {

        0: "genuine",

        1: "impersonation",

    },

}


joblib.dump(
    model_package,
    MODEL_PATH,
)


# ============================================================
# COMPLETE
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "V2 MODEL SAVED"
)

print(
    "=" * 70
)

print(
    MODEL_PATH
)

print(
    "\nIdentity verification training completed."
)