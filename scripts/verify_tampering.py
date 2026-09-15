from pathlib import Path
import csv
import sys

import cv2
import numpy as np

# ============================================================
# PROJECT PATH
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

# Make sure "backend" can be imported when this script is
# executed directly with:
# python scripts\verify_tampering.py
sys.path.insert(0, str(ROOT))

from backend.services.forensics import analyze_tampering


# ============================================================
# CONFIGURATION
# ============================================================

SYNTHETIC_DIR = ROOT / "datasets" / "synthetic" / "images"
DEMO_DIR = ROOT / "datasets" / "demo"

OUTPUT_DIR = ROOT / "models" / "tampering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = OUTPUT_DIR / "verification_results.csv"


# ============================================================
# EXPECTED LABELS FOR SYNTHETIC DATASET
# ============================================================

def get_expected_label(filename: str):
    """
    Determine the expected label from the synthetic dataset
    filename.

    Examples:
        source_0001_real.png
            -> REAL

        source_0001_text.png
            -> TAMPERED

        source_0001_photo.png
            -> TAMPERED
    """

    name = filename.lower()

    if "_real." in name:
        return "REAL"

    return "TAMPERED"


# ============================================================
# TAMPERING TYPE
# ============================================================

def get_tamper_type(filename: str):
    """
    Extract tampering category from synthetic filename.
    """

    name = filename.lower()

    categories = [
        "text",
        "photo",
        "erase",
        "copy_paste",
        "recompression",
    ]

    for category in categories:
        if f"_{category}." in name:
            return category

    if "_real." in name:
        return "none"

    return "unknown"


# ============================================================
# TEST ONE IMAGE
# ============================================================

def test_image(image_path: Path, expected_label=None, dataset="synthetic"):
    """
    Run the trained tampering model on one image.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "dataset": dataset,
            "filename": image_path.name,
            "expected": expected_label or "UNKNOWN",
            "prediction": "IMAGE LOAD FAILED",
            "tamper_probability": "",
            "real_probability": "",
            "correct": False,
            "status": "ERROR",
        }

    try:
        result, _ = analyze_tampering(image)

        prediction = result.get("prediction", "UNKNOWN")

        tamper_probability = result.get(
            "tamper_probability",
            None,
        )

        real_probability = result.get(
            "real_probability",
            None,
        )

        if expected_label is not None:
            correct = prediction == expected_label
        else:
            correct = ""

        return {
            "dataset": dataset,
            "filename": image_path.name,
            "expected": expected_label or "UNKNOWN",
            "prediction": prediction,
            "tamper_probability": tamper_probability,
            "real_probability": real_probability,
            "correct": correct,
            "status": "SUCCESS",
        }

    except Exception as error:

        return {
            "dataset": dataset,
            "filename": image_path.name,
            "expected": expected_label or "UNKNOWN",
            "prediction": "MODEL ERROR",
            "tamper_probability": "",
            "real_probability": "",
            "correct": False,
            "status": f"ERROR: {type(error).__name__}",
        }


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_summary(results):
    """
    Print useful statistics for the synthetic dataset.
    """

    synthetic = [
        r
        for r in results
        if r["dataset"] == "synthetic"
        and r["status"] == "SUCCESS"
    ]

    if not synthetic:
        print("No synthetic results available.")
        return

    total = len(synthetic)

    correct = sum(
        1
        for r in synthetic
        if r["correct"] is True
    )

    accuracy = correct / total if total else 0.0

    print()
    print("=" * 60)
    print("SYNTHETIC DATASET SUMMARY")
    print("=" * 60)

    print(f"Total images tested : {total}")
    print(f"Correct predictions : {correct}")
    print(f"Accuracy            : {accuracy:.4f}")

    # --------------------------------------------------------
    # Real detection
    # --------------------------------------------------------

    real_images = [
        r for r in synthetic
        if r["expected"] == "REAL"
    ]

    real_correct = [
        r for r in real_images
        if r["prediction"] == "REAL"
    ]

    real_accuracy = (
        len(real_correct) / len(real_images)
        if real_images
        else 0.0
    )

    print()
    print("REAL DOCUMENT PERFORMANCE")
    print("-" * 40)
    print(f"Real images         : {len(real_images)}")
    print(f"Correctly REAL      : {len(real_correct)}")
    print(f"False TAMPERED      : {len(real_images) - len(real_correct)}")
    print(f"Real accuracy       : {real_accuracy:.4f}")

    # --------------------------------------------------------
    # Tampered detection
    # --------------------------------------------------------

    tampered_images = [
        r for r in synthetic
        if r["expected"] == "TAMPERED"
    ]

    tampered_correct = [
        r for r in tampered_images
        if r["prediction"] == "TAMPERED"
    ]

    tampered_rate = (
        len(tampered_correct) / len(tampered_images)
        if tampered_images
        else 0.0
    )

    print()
    print("TAMPERED DOCUMENT PERFORMANCE")
    print("-" * 40)
    print(f"Tampered images    : {len(tampered_images)}")
    print(f"Correctly TAMPERED : {len(tampered_correct)}")
    print(f"Missed as REAL     : {len(tampered_images) - len(tampered_correct)}")
    print(f"Detection rate     : {tampered_rate:.4f}")


# ============================================================
# PER-TAMPERING-TYPE SUMMARY
# ============================================================

def print_type_summary(results):
    """
    Show performance separately for each tampering category.
    """

    synthetic = [
        r
        for r in results
        if r["dataset"] == "synthetic"
        and r["status"] == "SUCCESS"
    ]

    categories = [
        "text",
        "photo",
        "erase",
        "copy_paste",
        "recompression",
    ]

    print()
    print("=" * 60)
    print("PER-TAMPERING-TYPE PERFORMANCE")
    print("=" * 60)

    for category in categories:

        category_results = [
            r
            for r in synthetic
            if get_tamper_type(r["filename"]) == category
        ]

        if not category_results:
            continue

        detected = [
            r
            for r in category_results
            if r["prediction"] == "TAMPERED"
        ]

        missed = [
            r
            for r in category_results
            if r["prediction"] == "REAL"
        ]

        detection_rate = (
            len(detected) / len(category_results)
            if category_results
            else 0.0
        )

        print()
        print(category.upper())
        print("-" * 40)
        print(f"Images tested       : {len(category_results)}")
        print(f"Detected TAMPERED   : {len(detected)}")
        print(f"Missed as REAL      : {len(missed)}")
        print(f"Detection rate      : {detection_rate:.4f}")


# ============================================================
# DEMO SUMMARY
# ============================================================

def print_demo_summary(results):
    """
    Print results for the five manually generated demo files.
    """

    demo = [
        r
        for r in results
        if r["dataset"] == "demo"
        and r["status"] == "SUCCESS"
    ]

    if not demo:
        return

    print()
    print("=" * 60)
    print("DEMO SPECIMEN VERIFICATION")
    print("=" * 60)

    for result in demo:

        print()
        print(f"File       : {result['filename']}")
        print(f"Prediction : {result['prediction']}")

        if result["tamper_probability"] != "":
            print(
                f"Tamper prob: "
                f"{float(result['tamper_probability']):.4f}"
            )

        if result["real_probability"] != "":
            print(
                f"Real prob  : "
                f"{float(result['real_probability']):.4f}"
            )


# ============================================================
# SAVE CSV
# ============================================================

def save_csv(results):
    """
    Save every prediction to CSV.
    """

    fieldnames = [
        "dataset",
        "filename",
        "expected",
        "prediction",
        "tamper_probability",
        "real_probability",
        "correct",
        "status",
    ]

    with open(
        CSV_FILE,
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
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("TRAINED TAMPERING MODEL - COMPLETE VERIFICATION")
    print("=" * 60)

    print()
    print(f"Project root : {ROOT}")
    print(f"Model        : models/tampering/best_resnet18_tampering_balanced.pt")

    results = []

    # ========================================================
    # SYNTHETIC DATASET
    # ========================================================

    print()
    print("=" * 60)
    print("TESTING SYNTHETIC DATASET")
    print("=" * 60)

    if not SYNTHETIC_DIR.exists():

        print()
        print("ERROR: Synthetic dataset directory not found:")
        print(SYNTHETIC_DIR)
        return

    synthetic_files = sorted(
        SYNTHETIC_DIR.glob("*.png")
    )

    print()
    print(f"Synthetic images found : {len(synthetic_files)}")

    if len(synthetic_files) == 0:
        print("No synthetic images found.")
        return

    for index, image_path in enumerate(
        synthetic_files,
        start=1,
    ):

        expected = get_expected_label(
            image_path.name
        )

        result = test_image(
            image_path,
            expected_label=expected,
            dataset="synthetic",
        )

        results.append(result)

        # Progress every 25 images.
        if index % 25 == 0 or index == len(synthetic_files):
            print(
                f"Processed {index}/{len(synthetic_files)}"
            )

    # ========================================================
    # DEMO DATASET
    # ========================================================

    print()
    print("=" * 60)
    print("TESTING DEMO SPECIMENS")
    print("=" * 60)

    if DEMO_DIR.exists():

        demo_files = sorted(
            DEMO_DIR.glob("*.png")
        )

        print()
        print(f"Demo images found : {len(demo_files)}")

        for image_path in demo_files:

            # Expected labels for known demo files.
            name = image_path.name.lower()

            if "real" in name:
                expected = "REAL"
            elif (
                "tampered" in name
                or "deepfake" in name
            ):
                expected = "TAMPERED"
            else:
                expected = None

            result = test_image(
                image_path,
                expected_label=expected,
                dataset="demo",
            )

            results.append(result)

    else:
        print("Demo directory not found.")

    # ========================================================
    # PRINT REPORTS
    # ========================================================

    print_summary(results)

    print_type_summary(results)

    print_demo_summary(results)

    # ========================================================
    # SAVE CSV
    # ========================================================

    save_csv(results)

    print()
    print("=" * 60)
    print("VERIFICATION COMPLETE")
    print("=" * 60)

    print()
    print("CSV report:")
    print(CSV_FILE)

    print()
    print("The CSV contains:")
    print("  - Every synthetic image")
    print("  - Expected label")
    print("  - Model prediction")
    print("  - Tamper probability")
    print("  - Real probability")
    print("  - Correct/incorrect status")
    print("  - Demo specimen results")

    print()
    print("IMPORTANT:")
    print(
        "The synthetic dataset results measure performance "
        "on your generated synthetic data."
    )
    print(
        "They must NOT be presented as real-world "
        "tampering-detection performance."
    )


if __name__ == "__main__":
    main()