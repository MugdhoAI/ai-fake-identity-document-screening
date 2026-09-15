from pathlib import Path
import csv
import random

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "datasets" / "identity"
IMAGES_DIR = OUTPUT_DIR / "images"
METADATA_FILE = OUTPUT_DIR / "metadata.csv"

NUM_IDENTITIES = 100

IMAGE_WIDTH = 1100
IMAGE_HEIGHT = 690

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def ensure_directories():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def clean_old_dataset():
    """
    Remove old identity images and metadata so that the
    regenerated dataset is completely fresh.
    """

    if IMAGES_DIR.exists():
        for file in IMAGES_DIR.glob("*.png"):
            file.unlink()

    if METADATA_FILE.exists():
        METADATA_FILE.unlink()


def make_background():
    """
    Create a clean fictional ID-card/document background.
    """

    image = np.full(
        (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
        245,
        dtype=np.uint8,
    )

    # Subtle border
    cv2.rectangle(
        image,
        (15, 15),
        (IMAGE_WIDTH - 15, IMAGE_HEIGHT - 15),
        (180, 180, 180),
        3,
    )

    # Header
    cv2.rectangle(
        image,
        (30, 30),
        (IMAGE_WIDTH - 30, 130),
        (225, 230, 235),
        -1,
    )

    cv2.putText(
        image,
        "FICTIONAL IDENTITY DOCUMENT",
        (55, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.6,
        (35, 35, 35),
        3,
        cv2.LINE_AA,
    )

    return image


def create_face(seed):
    """
    Create a large, high-contrast synthetic face.

    The face is deliberately large and frontal so that
    OpenCV Haar detection has a reasonable chance of finding it.
    """

    rng = np.random.default_rng(seed)

    face = np.zeros(
        (360, 300, 3),
        dtype=np.uint8,
    )

    face[:] = (225, 225, 225)

    center_x = 150
    center_y = 175

    # Neck
    cv2.rectangle(
        face,
        (110, 280),
        (190, 359),
        (170, 145, 125),
        -1,
    )

    # Head
    skin = (
        int(rng.integers(150, 205)),
        int(rng.integers(165, 215)),
        int(rng.integers(185, 225)),
    )

    cv2.ellipse(
        face,
        (center_x, center_y),
        (105, 135),
        0,
        0,
        360,
        skin,
        -1,
    )

    # Hair
    hair = (
        int(rng.integers(20, 70)),
        int(rng.integers(20, 70)),
        int(rng.integers(20, 70)),
    )

    cv2.ellipse(
        face,
        (center_x, 95),
        (108, 75),
        0,
        180,
        360,
        hair,
        -1,
    )

    # Eyes
    eye_y = 155

    cv2.ellipse(
        face,
        (112, eye_y),
        (25, 13),
        0,
        0,
        360,
        (245, 245, 245),
        -1,
    )

    cv2.ellipse(
        face,
        (188, eye_y),
        (25, 13),
        0,
        0,
        360,
        (245, 245, 245),
        -1,
    )

    cv2.circle(
        face,
        (112, eye_y),
        8,
        (30, 30, 30),
        -1,
    )

    cv2.circle(
        face,
        (188, eye_y),
        8,
        (30, 30, 30),
        -1,
    )

    # Nose
    cv2.line(
        face,
        (150, 165),
        (138, 220),
        (100, 90, 80),
        5,
        cv2.LINE_AA,
    )

    cv2.line(
        face,
        (138, 220),
        (160, 220),
        (100, 90, 80),
        4,
        cv2.LINE_AA,
    )

    # Mouth
    cv2.ellipse(
        face,
        (150, 250),
        (38, 15),
        0,
        0,
        180,
        (80, 60, 60),
        4,
    )

    # Slight face texture
    noise = rng.normal(
        0,
        2,
        face.shape,
    ).astype(np.int16)

    face = np.clip(
        face.astype(np.int16) + noise,
        0,
        255,
    ).astype(np.uint8)

    return face


def place_face(document, face):
    """
    Place the face on the right side of the document.
    """

    target_w = 300
    target_h = 360

    face = cv2.resize(
        face,
        (target_w, target_h),
        interpolation=cv2.INTER_AREA,
    )

    x = IMAGE_WIDTH - target_w - 80
    y = 190

    document[
        y:y + target_h,
        x:x + target_w
    ] = face

    # Face border
    cv2.rectangle(
        document,
        (x, y),
        (x + target_w, y + target_h),
        (80, 80, 80),
        3,
    )

    return document


def add_document_text(image, identity_number, variant):
    """
    Add fictional document fields.
    """

    color = (45, 45, 45)

    fields = [
        ("IDENTITY NO.", f"FI-{identity_number:04d}"),
        ("NAME", f"PERSON {identity_number:04d}"),
        ("DATE OF BIRTH", f"{1990 + identity_number % 20:04d}-05-15"),
        ("NATIONALITY", "FICTIONAL"),
        ("DOCUMENT TYPE", "SYNTHETIC ID"),
    ]

    y = 210

    for label, value in fields:

        cv2.putText(
            image,
            label,
            (70, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (90, 90, 90),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            image,
            value,
            (70, y + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
            cv2.LINE_AA,
        )

        y += 75

    cv2.putText(
        image,
        variant,
        (70, IMAGE_HEIGHT - 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (100, 100, 100),
        2,
        cv2.LINE_AA,
    )

    return image


# ============================================================
# IMAGE GENERATION
# ============================================================

def generate_reference(identity_id):
    document = make_background()

    face = create_face(identity_id)

    document = place_face(
        document,
        face,
    )

    document = add_document_text(
        document,
        identity_id,
        "REFERENCE IMAGE",
    )

    return document


def generate_genuine(identity_id, reference_face):
    document = make_background()

    # Use the SAME identity face.
    document = place_face(
        document,
        reference_face.copy(),
    )

    document = add_document_text(
        document,
        identity_id,
        "GENUINE DOCUMENT",
    )

    return document


def generate_impersonated(identity_id, other_face):
    document = make_background()

    # Deliberately use another person's face.
    document = place_face(
        document,
        other_face.copy(),
    )

    document = add_document_text(
        document,
        identity_id,
        "IMPERSONATED DOCUMENT",
    )

    return document


# ============================================================
# MAIN DATASET GENERATION
# ============================================================

def main():

    print("=" * 60)
    print("GENERATING SYNTHETIC IDENTITY-IMPERSONATION DATASET")
    print("=" * 60)

    ensure_directories()

    print()
    print("Cleaning previous identity dataset...")
    clean_old_dataset()

    print("Creating synthetic identities...")

    faces = {}

    # --------------------------------------------------------
    # Generate reference faces
    # --------------------------------------------------------

    for identity_id in range(1, NUM_IDENTITIES + 1):

        faces[identity_id] = create_face(
            identity_id
        )

    rows = []

    # --------------------------------------------------------
    # Generate documents
    # --------------------------------------------------------

    for identity_id in range(1, NUM_IDENTITIES + 1):

        person_id = f"person_{identity_id:04d}"

        reference_path = (
            IMAGES_DIR
            / f"{person_id}_reference.png"
        )

        genuine_path = (
            IMAGES_DIR
            / f"{person_id}_genuine.png"
        )

        impersonated_path = (
            IMAGES_DIR
            / f"{person_id}_impersonated.png"
        )

        # Reference
        reference = generate_reference(
            identity_id
        )

        cv2.imwrite(
            str(reference_path),
            reference,
        )

        rows.append(
            [
                person_id,
                str(
                    reference_path.relative_to(ROOT)
                ).replace("\\", "/"),
                "reference",
                "reference",
                person_id,
            ]
        )

        # Genuine document
        genuine = generate_genuine(
            identity_id,
            faces[identity_id],
        )

        cv2.imwrite(
            str(genuine_path),
            genuine,
        )

        rows.append(
            [
                person_id,
                str(
                    genuine_path.relative_to(ROOT)
                ).replace("\\", "/"),
                "document",
                "match",
                person_id,
            ]
        )

        # ----------------------------------------------------
        # Impersonation
        #
        # Select another identity's face.
        # ----------------------------------------------------

        other_id = (
            identity_id % NUM_IDENTITIES
        ) + 1

        impersonated = generate_impersonated(
            identity_id,
            faces[other_id],
        )

        cv2.imwrite(
            str(impersonated_path),
            impersonated,
        )

        rows.append(
            [
                person_id,
                str(
                    impersonated_path.relative_to(ROOT)
                ).replace("\\", "/"),
                "document",
                "mismatch",
                person_id,
            ]
        )

    # --------------------------------------------------------
    # Write metadata
    # --------------------------------------------------------

    with open(
        METADATA_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "identity_id",
                "image_path",
                "image_type",
                "label",
                "pair_id",
            ]
        )

        writer.writerows(rows)

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("IDENTITY DATASET CREATED")
    print("=" * 60)

    print(f"Identities : {NUM_IDENTITIES}")
    print(f"Images     : {len(rows)}")
    print(f"Images dir : {IMAGES_DIR}")
    print(f"Metadata   : {METADATA_FILE}")

    print()
    print("Each identity contains:")
    print("  - reference image")
    print("  - genuine document")
    print("  - impersonated document")

    print()
    print("Labels:")
    print("  - reference")
    print("  - match")
    print("  - mismatch")

    print()
    print("IMPORTANT:")
    print("All identities and documents are fictional.")
    print("The impersonated document intentionally uses")
    print("another synthetic identity's face.")
    print("=" * 60)


if __name__ == "__main__":
    main()