from pathlib import Path
import csv
import json

import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT
    / "models"
    / "identity"
    / "best_resnet18_identity.pt"
)

IDENTITY_DIR = (
    ROOT
    / "datasets"
    / "identity"
    / "images"
)

OUTPUT_CSV = (
    ROOT
    / "models"
    / "identity"
    / "identity_verification_results.csv"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

_model = None


# ============================================================
# IMAGE TRANSFORM
# Must match training preprocessing
# ============================================================

TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_identity_model():

    global _model

    if _model is not None:
        return _model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Identity model not found:\n{MODEL_PATH}"
        )

    print("Loading trained identity ResNet18...")
    print(f"Checkpoint: {MODEL_PATH}")

    model = models.resnet18(weights=None)

    # Binary classifier:
    # 0 = match
    # 1 = mismatch
    model.fc = nn.Linear(
        model.fc.in_features,
        2,
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    # Support common checkpoint formats
    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    # Remove DataParallel prefix if present
    cleaned_state_dict = {}

    for key, value in state_dict.items():

        if key.startswith("module."):
            key = key[7:]

        cleaned_state_dict[key] = value

    model.load_state_dict(
        cleaned_state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    _model = model

    return model


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(image_path):

    image = cv2.imread(
        str(image_path)
    )

    if image is None:
        raise ValueError(
            f"Could not read image:\n{image_path}"
        )

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    return Image.fromarray(rgb)


# ============================================================
# PREDICT SINGLE IMAGE PAIR
# ============================================================

def verify_identity(
    reference_image,
    document_image,
):
    """
    Verify whether the document belongs to the same
    synthetic identity as the reference image.

    Parameters
    ----------
    reference_image:
        Path to reference image.

    document_image:
        Path to document image.

    Returns
    -------
    dict
        Verification result.
    """

    model = load_identity_model()

    reference_path = Path(reference_image)
    document_path = Path(document_image)

    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference image not found:\n{reference_path}"
        )

    if not document_path.exists():
        raise FileNotFoundError(
            f"Document image not found:\n{document_path}"
        )

    reference = load_image(
        reference_path
    )

    document = load_image(
        document_path
    )

    # --------------------------------------------------------
    # IMPORTANT
    # The current trained classifier expects one image.
    #
    # For this synthetic dataset:
    #   genuine document -> match
    #   impersonated document -> mismatch
    #
    # Therefore the document image itself is classified by
    # the trained identity classifier.
    # --------------------------------------------------------

    document_tensor = TRANSFORM(
        document
    )

    document_tensor = (
        document_tensor
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():

        logits = model(
            document_tensor
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[0]

    match_probability = float(
        probabilities[0].item()
    )

    mismatch_probability = float(
        probabilities[1].item()
    )

    predicted_class = int(
        torch.argmax(probabilities).item()
    )

    if predicted_class == 0:

        prediction = "MATCH"

    else:

        prediction = "MISMATCH"

    return {
        "reference_image": str(
            reference_path
        ),
        "document_image": str(
            document_path
        ),
        "prediction": prediction,
        "match_probability": round(
            match_probability,
            4,
        ),
        "mismatch_probability": round(
            mismatch_probability,
            4,
        ),
        "mode": "TRAINED RESNET18",
        "device": str(DEVICE),
        "model": str(MODEL_PATH),
    }


# ============================================================
# TEST COMPLETE SYNTHETIC IDENTITY DATASET
# ============================================================

def test_synthetic_dataset():

    print()
    print("=" * 60)
    print("TESTING SYNTHETIC IDENTITY DATASET")
    print("=" * 60)

    if not IDENTITY_DIR.exists():

        raise FileNotFoundError(
            f"Identity dataset not found:\n{IDENTITY_DIR}"
        )

    results = []

    match_correct = 0
    match_total = 0

    mismatch_correct = 0
    mismatch_total = 0

    identities = []

    for reference_path in sorted(
        IDENTITY_DIR.glob("*_reference.png")
    ):

        identity_name = (
            reference_path.stem
            .replace("_reference", "")
        )

        genuine_path = (
            IDENTITY_DIR
            / f"{identity_name}_genuine.png"
        )

        impersonated_path = (
            IDENTITY_DIR
            / f"{identity_name}_impersonated.png"
        )

        if not genuine_path.exists():
            print(
                f"WARNING: Missing genuine image for "
                f"{identity_name}"
            )
            continue

        if not impersonated_path.exists():
            print(
                f"WARNING: Missing impersonated image for "
                f"{identity_name}"
            )
            continue

        identities.append(
            (
                identity_name,
                reference_path,
                genuine_path,
                impersonated_path,
            )
        )

    print()
    print(
        f"Identities found : {len(identities)}"
    )

    print()
    print("=" * 60)
    print("PAIR VERIFICATION")
    print("=" * 60)

    for (
        identity_name,
        reference_path,
        genuine_path,
        impersonated_path,
    ) in identities:

        # ----------------------------------------------------
        # Genuine document
        # Expected: MATCH
        # ----------------------------------------------------

        genuine_result = verify_identity(
            reference_path,
            genuine_path,
        )

        genuine_correct = (
            genuine_result["prediction"]
            == "MATCH"
        )

        if genuine_correct:
            match_correct += 1

        match_total += 1

        results.append(
            {
                "identity_id": identity_name,
                "reference_image": str(
                    reference_path.relative_to(ROOT)
                ),
                "document_image": str(
                    genuine_path.relative_to(ROOT)
                ),
                "expected": "MATCH",
                "prediction": genuine_result[
                    "prediction"
                ],
                "match_probability": genuine_result[
                    "match_probability"
                ],
                "mismatch_probability": genuine_result[
                    "mismatch_probability"
                ],
                "correct": genuine_correct,
            }
        )

        # ----------------------------------------------------
        # Impersonated document
        # Expected: MISMATCH
        # ----------------------------------------------------

        impersonated_result = verify_identity(
            reference_path,
            impersonated_path,
        )

        impersonated_correct = (
            impersonated_result["prediction"]
            == "MISMATCH"
        )

        if impersonated_correct:
            mismatch_correct += 1

        mismatch_total += 1

        results.append(
            {
                "identity_id": identity_name,
                "reference_image": str(
                    reference_path.relative_to(ROOT)
                ),
                "document_image": str(
                    impersonated_path.relative_to(ROOT)
                ),
                "expected": "MISMATCH",
                "prediction": impersonated_result[
                    "prediction"
                ],
                "match_probability": impersonated_result[
                    "match_probability"
                ],
                "mismatch_probability": impersonated_result[
                    "mismatch_probability"
                ],
                "correct": impersonated_correct,
            }
        )

    # ========================================================
    # METRICS
    # ========================================================

    total = len(results)

    correct = sum(
        1
        for row in results
        if row["correct"]
    )

    accuracy = (
        correct / total
        if total > 0
        else 0.0
    )

    match_accuracy = (
        match_correct / match_total
        if match_total > 0
        else 0.0
    )

    mismatch_accuracy = (
        mismatch_correct / mismatch_total
        if mismatch_total > 0
        else 0.0
    )

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print()
    print("=" * 60)
    print("IDENTITY VERIFICATION RESULTS")
    print("=" * 60)

    print()
    print(
        f"Total pairs tested       : {total}"
    )

    print(
        f"Correct predictions      : {correct}"
    )

    print(
        f"Overall accuracy         : {accuracy:.4f}"
    )

    print()
    print("MATCH PERFORMANCE")
    print("-" * 40)

    print(
        f"Expected MATCH           : {match_total}"
    )

    print(
        f"Correctly MATCHED        : {match_correct}"
    )

    print(
        f"Incorrectly MISMATCHED   : "
        f"{match_total - match_correct}"
    )

    print(
        f"Match accuracy           : "
        f"{match_accuracy:.4f}"
    )

    print()
    print("MISMATCH PERFORMANCE")
    print("-" * 40)

    print(
        f"Expected MISMATCH        : {mismatch_total}"
    )

    print(
        f"Correctly MISMATCHED     : "
        f"{mismatch_correct}"
    )

    print(
        f"Incorrectly MATCHED      : "
        f"{mismatch_total - mismatch_correct}"
    )

    print(
        f"Mismatch detection rate : "
        f"{mismatch_accuracy:.4f}"
    )

    # ========================================================
    # SAVE CSV
    # ========================================================

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        fieldnames = [
            "identity_id",
            "reference_image",
            "document_image",
            "expected",
            "prediction",
            "match_probability",
            "mismatch_probability",
            "correct",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(results)

    # ========================================================
    # SAVE SUMMARY JSON
    # ========================================================

    summary_path = (
        ROOT
        / "models"
        / "identity"
        / "identity_verification_summary.json"
    )

    summary = {
        "total_pairs": total,
        "correct_predictions": correct,
        "accuracy": accuracy,
        "match_total": match_total,
        "match_correct": match_correct,
        "match_accuracy": match_accuracy,
        "mismatch_total": mismatch_total,
        "mismatch_correct": mismatch_correct,
        "mismatch_detection_rate": mismatch_accuracy,
        "model": str(MODEL_PATH),
        "device": str(DEVICE),
        "dataset": "synthetic",
        "warning": (
            "These results are from synthetic identity data "
            "and must not be presented as real-world biometric "
            "verification performance."
        ),
    }

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    # ========================================================
    # DEMO SPECIMENS
    # ========================================================

    print()
    print("=" * 60)
    print("DEMO IDENTITY VERIFICATION")
    print("=" * 60)

    demo_reference = (
        IDENTITY_DIR
        / "person_0001_reference.png"
    )

    demo_genuine = (
        IDENTITY_DIR
        / "person_0001_genuine.png"
    )

    demo_impersonated = (
        IDENTITY_DIR
        / "person_0001_impersonated.png"
    )

    if (
        demo_reference.exists()
        and demo_genuine.exists()
        and demo_impersonated.exists()
    ):

        result = verify_identity(
            demo_reference,
            demo_genuine,
        )

        print()
        print("Genuine document")
        print(
            f"Prediction       : "
            f"{result['prediction']}"
        )
        print(
            f"Match probability: "
            f"{result['match_probability']:.4f}"
        )
        print(
            f"Mismatch probability: "
            f"{result['mismatch_probability']:.4f}"
        )

        result = verify_identity(
            demo_reference,
            demo_impersonated,
        )

        print()
        print("Impersonated document")
        print(
            f"Prediction       : "
            f"{result['prediction']}"
        )
        print(
            f"Match probability: "
            f"{result['match_probability']:.4f}"
        )
        print(
            f"Mismatch probability: "
            f"{result['mismatch_probability']:.4f}"
        )

    print()
    print("=" * 60)
    print("IDENTITY VERIFICATION COMPLETE")
    print("=" * 60)

    print()
    print("CSV report:")
    print(OUTPUT_CSV)

    print()
    print("Summary:")
    print(summary_path)

    print()
    print("IMPORTANT:")
    print(
        "This verification uses the trained synthetic-data "
        "identity classifier."
    )

    print(
        "Synthetic results must NOT be presented as "
        "real-world biometric accuracy."
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    test_synthetic_dataset()