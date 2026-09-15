"""Extract individual V2 source portraits from face collages."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis


ROOT = Path(__file__).resolve().parents[1]
IDENTITY_DIR = ROOT / "datasets" / "identity_v2"
COLLAGE_DIR = IDENTITY_DIR / "raw_collages"
SOURCE_DIR = IDENTITY_DIR / "source_faces"
REVIEW_DIR = SOURCE_DIR / "review"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_paths(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_collages() -> list[Path]:
    collages = image_paths(COLLAGE_DIR) if COLLAGE_DIR.is_dir() else []
    if collages:
        return collages

    return sorted(
        path
        for path in IDENTITY_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and path.name not in {"test_face.jpg"}
        and not any(SOURCE_DIR.glob(f"collage_{path.stem}_*.png"))
    )


def load_detector() -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def axis_groups(values: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(values)
    if ordered.size == 0:
        return ordered, np.array([], dtype=np.int32)
    gaps = np.diff(ordered)
    threshold = max(12.0, limit * 0.08)
    group_ids = np.zeros(ordered.size, dtype=np.int32)
    group_ids[1:] = np.cumsum(gaps > threshold)
    centers = np.array(
        [ordered[group_ids == group_id].mean() for group_id in np.unique(group_ids)],
        dtype=np.float32,
    )
    return centers, group_ids


def crop_bounds(
    image_shape: tuple[int, ...], centers: np.ndarray, index: int
) -> tuple[int, int, int, int]:
    height, width = image_shape[:2]
    x_centers, _ = axis_groups(centers[:, 0], width)
    y_centers, _ = axis_groups(centers[:, 1], height)
    center_x, center_y = centers[index]
    x_group = int(np.argmin(np.abs(x_centers - center_x)))
    y_group = int(np.argmin(np.abs(y_centers - center_y)))

    left = (x_centers[x_group - 1] + x_centers[x_group]) / 2 if x_group else 0
    right = (x_centers[x_group] + x_centers[x_group + 1]) / 2 if x_group + 1 < len(x_centers) else width
    top = (y_centers[y_group - 1] + y_centers[y_group]) / 2 if y_group else 0
    bottom = (y_centers[y_group] + y_centers[y_group + 1]) / 2 if y_group + 1 < len(y_centers) else height

    return (
        max(0, int(round(left))),
        max(0, int(round(top))),
        min(width, int(round(right))),
        min(height, int(round(bottom))),
    )


def save_candidate(
    app: FaceAnalysis,
    image: np.ndarray,
    bounds: tuple[int, int, int, int],
    output_path: Path,
    review_path: Path,
) -> bool:
    left, top, right, bottom = bounds
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return False

    faces = app.get(crop)
    destination = output_path if len(faces) == 1 else review_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), crop):
        raise RuntimeError(f"Could not write crop: {destination}")
    return len(faces) == 1


def unused_path(path: Path) -> Path:
    if not path.exists():
        return path
    for number in range(2, 1000):
        candidate = path.with_name(f"{path.stem}_{number}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find an unused output name for {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clean-extracted",
        action="store_true",
        help="Remove only prior collage-derived crops before extraction.",
    )
    args = parser.parse_args()

    collages = find_collages()
    if not collages:
        raise FileNotFoundError(
            f"No collage images found in {COLLAGE_DIR} or {IDENTITY_DIR}"
        )

    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    if args.clean_extracted:
        for path in list(SOURCE_DIR.glob("collage_*_*.png")) + list(REVIEW_DIR.glob("collage_*_*.png")):
            path.unlink()

    app = load_detector()
    extracted = 0
    review = 0

    print("IDENTITY V2 COLLAGE PREPROCESSING")
    for collage_path in collages:
        image = cv2.imread(str(collage_path))
        if image is None:
            print(f"{collage_path.name}: unreadable, skipped")
            continue

        faces = app.get(image)
        centers = np.array(
            [[(face.bbox[0] + face.bbox[2]) / 2, (face.bbox[1] + face.bbox[3]) / 2] for face in faces],
            dtype=np.float32,
        )
        print(f"{collage_path.name}: {len(faces)} faces detected ({image.shape[1]}x{image.shape[0]})")

        for index in range(len(faces)):
            bounds = crop_bounds(image.shape, centers, index)
            stem = f"collage_{collage_path.stem}_{index + 1:02d}"
            output_path = unused_path(SOURCE_DIR / f"{stem}.png")
            review_path = unused_path(REVIEW_DIR / f"{stem}.png")
            if save_candidate(app, image, bounds, output_path, review_path):
                extracted += 1
            else:
                review += 1

    print(f"Portrait crops saved for validation: {extracted}")
    print(f"Ambiguous crops retained for review: {review}")
    print(f"Review directory: {REVIEW_DIR}")


if __name__ == "__main__":
    main()