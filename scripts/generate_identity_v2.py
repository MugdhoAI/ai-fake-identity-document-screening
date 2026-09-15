"""Generate the isolated InsightFace-backed identity V2 dataset.

The portraits are deterministic, fictional raster images. They use layered
shading, texture, and facial features rather than the V1 vector face.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "datasets" / "identity_v2"
IMAGES_DIR = OUTPUT_DIR / "images"
METADATA_PATH = OUTPUT_DIR / "metadata.csv"

NUM_IDENTITIES = 100
PORTRAIT_SIZE = (520, 680)


def _ellipse_mask(size: tuple[int, int], center: tuple[int, int], axes: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(size, dtype=np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
    return mask


def create_portrait(seed: int) -> np.ndarray:
    """Create one large, single, fictional portrait with photographic cues."""
    rng = np.random.default_rng(seed)
    width, height = PORTRAIT_SIZE
    image = np.zeros((height, width, 3), dtype=np.float32)

    background = np.array(rng.integers(105, 205, size=3), dtype=np.float32)
    image[:] = background
    image = cv2.GaussianBlur(image, (0, 0), 18)

    cx = width // 2 + int(rng.integers(-18, 19))
    cy = 292 + int(rng.integers(-12, 13))
    face_w = int(rng.integers(250, 285))
    face_h = int(rng.integers(300, 340))
    skin = np.array(
        [rng.integers(95, 155), rng.integers(125, 190), rng.integers(155, 220)],
        dtype=np.float32,
    )

    neck_top = cy + face_h - 55
    skin_color = tuple(int(value) for value in skin)
    cv2.rectangle(image, (cx - 70, neck_top), (cx + 70, height), skin_color, -1)
    face_mask = _ellipse_mask((height, width), (cx, cy), (face_w, face_h))
    face_layer = np.empty_like(image)
    face_layer[:] = skin
    image = np.where(face_mask[..., None] > 0, face_layer, image)

    # Soft directional lighting makes the portrait less like flat vector art.
    yy, xx = np.mgrid[:height, :width]
    light = 1.0 + 0.16 * ((xx - cx) / max(face_w, 1)) - 0.10 * ((yy - cy) / max(face_h, 1))
    image = np.where(face_mask[..., None] > 0, image * light[..., None], image)

    hair = tuple(int(value) for value in rng.integers(18, 75, size=3))
    hair_mask = _ellipse_mask((height, width), (cx, cy - face_h // 2 + 25), (face_w + 12, face_h // 2))
    image = np.where(hair_mask[..., None] > 0, np.array(hair, dtype=np.float32), image)
    image = cv2.ellipse(image, (cx, cy - face_h // 2 + 45), (face_w + 8, 35), 0, 0, 180, hair, -1)

    eye_y = cy - int(face_h * 0.08)
    eye_gap = int(face_w * 0.48)
    eye_size = max(16, int(face_w * 0.12))
    for eye_x in (cx - eye_gap, cx + eye_gap):
        cv2.ellipse(image, (eye_x, eye_y), (eye_size, eye_size // 2), 0, 0, 360, (238, 238, 235), -1)
        cv2.circle(image, (eye_x, eye_y), max(5, eye_size // 3), (35, 30, 28), -1, cv2.LINE_AA)
        cv2.circle(image, (eye_x - 2, eye_y - 2), 2, (245, 245, 245), -1, cv2.LINE_AA)

    nose_y = cy + int(face_h * 0.17)
    cv2.line(image, (cx, eye_y + 20), (cx - 10, nose_y), (105, 82, 76), 5, cv2.LINE_AA)
    cv2.ellipse(image, (cx - 2, nose_y), (25, 10), 0, 0, 180, (105, 82, 76), 3, cv2.LINE_AA)

    mouth_y = cy + int(face_h * 0.49)
    cv2.ellipse(image, (cx, mouth_y), (int(face_w * 0.19), 13), 0, 0, 180, (105, 48, 55), 5, cv2.LINE_AA)
    cv2.ellipse(image, (cx, mouth_y - 2), (int(face_w * 0.16), 8), 0, 180, 360, (180, 86, 90), 3, cv2.LINE_AA)

    # Fine grain and a mild blur preserve edges while adding raster texture.
    noise = rng.normal(0, 3.0, image.shape).astype(np.float32)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    return image


def make_document(portrait: np.ndarray, identity_number: int, variant: str) -> np.ndarray:
    width, height = 1100, 690
    document = np.full((height, width, 3), (238, 243, 242), dtype=np.uint8)
    cv2.rectangle(document, (18, 18), (width - 18, height - 18), (35, 86, 92), 4)
    cv2.putText(document, "FICTIONAL IDENTITY SPECIMEN", (62, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (28, 77, 84), 2, cv2.LINE_AA)
    cv2.putText(document, "SYNTHETIC / NOT VALID", (64, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (175, 48, 56), 2, cv2.LINE_AA)

    portrait = cv2.resize(portrait, (380, 500), interpolation=cv2.INTER_AREA)
    document[125:625, 40:420] = portrait
    cv2.rectangle(document, (40, 125), (420, 625), (38, 86, 92), 3)
    fields = [("CLAIMED ID", f"PERSON {identity_number:04d}"), ("DOCUMENT", "SYNTHETIC ID"), ("STATUS", variant)]
    for row, (label, value) in enumerate(fields):
        y = 235 + row * 78
        cv2.putText(document, label, (475, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (66, 91, 95), 2, cv2.LINE_AA)
        cv2.putText(document, value, (475, y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (22, 35, 38), 2, cv2.LINE_AA)
    cv2.putText(document, "ALL DATA IS FICTIONAL", (475, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (175, 48, 56), 2, cv2.LINE_AA)
    return document


def create_test_image() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "test_face.jpg"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing test image: {path}")
    if not cv2.imwrite(str(path), make_document(create_portrait(1), 1, "TEST IMAGE")):
        raise RuntimeError(f"Could not write test image: {path}")
    return path


def generate_dataset() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(IMAGES_DIR.glob("*.png"))
    if existing or METADATA_PATH.exists():
        raise FileExistsError("V2 output is non-empty; refusing to overwrite existing files.")

    faces = {number: create_portrait(number) for number in range(1, NUM_IDENTITIES + 2)}
    rows = []
    for number in range(1, NUM_IDENTITIES + 1):
        identity_id = f"person_{number:04d}"
        other_number = number + 1
        samples = [("reference", "reference", faces[number], identity_id), ("genuine", "match", faces[number], identity_id), ("impersonated", "mismatch", faces[other_number], f"person_{other_number:04d}")]
        for image_type, label, face, presented_identity in samples:
            path = IMAGES_DIR / f"{identity_id}_{image_type}.png"
            if not cv2.imwrite(str(path), make_document(face, number, image_type.upper())):
                raise RuntimeError(f"Could not write image: {path}")
            rows.append({"identity_id": identity_id, "image_path": path.relative_to(ROOT).as_posix(), "image_type": image_type, "label": label, "pair_id": identity_id, "source_identity": presented_identity, "presented_identity": presented_identity})

    with METADATA_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated identities: {NUM_IDENTITIES}")
    print(f"Generated images: {len(rows)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-one", action="store_true", help="Create one test document only")
    args = parser.parse_args()
    if args.test_one:
        print(create_test_image())
    else:
        generate_dataset()


if __name__ == "__main__":
    main()