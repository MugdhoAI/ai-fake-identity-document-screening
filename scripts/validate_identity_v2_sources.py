"""Validate externally supplied V2 source portraits with InsightFace Buffalo_L."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "datasets" / "identity_v2" / "source_faces"
REPORT_PATH = ROOT / "reports" / "identity_v2_source_validation.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REPORT_FIELDS = [
    "filename",
    "faces_detected",
    "detection_score",
    "embedding_dimension",
    "valid",
]


def load_insightface() -> FaceAnalysis:
    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def validate_image(app: FaceAnalysis, image_path: Path) -> dict[str, object]:
    image = cv2.imread(str(image_path))
    if image is None:
        return {
            "filename": image_path.name,
            "faces_detected": 0,
            "detection_score": "N/A (unreadable image)",
            "embedding_dimension": "N/A",
            "valid": False,
        }

    faces = app.get(image)
    scores = [f"{float(face.det_score):.6f}" for face in faces]
    embedding_dimension: object = "N/A"
    valid_embedding = False

    if len(faces) == 1:
        embedding = getattr(faces[0], "embedding", None)
        if embedding is not None:
            embedding_dimension = int(np.asarray(embedding).size)
            values = np.asarray(embedding, dtype=np.float32)
            valid_embedding = (
                values.size == 512
                and np.isfinite(values).all()
                and float(np.linalg.norm(values)) > 0
            )

    return {
        "filename": image_path.name,
        "faces_detected": len(faces),
        "detection_score": ";".join(scores) if scores else "N/A",
        "embedding_dimension": embedding_dimension,
        "valid": len(faces) == 1 and valid_embedding,
    }


def main() -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        path for path in SOURCE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    print("IDENTITY V2 SOURCE-FACE VALIDATION")
    print(f"Source directory: {SOURCE_DIR}")
    print("Loading InsightFace Buffalo_L...")
    app = load_insightface()
    rows = [validate_image(app, path) for path in image_paths]

    with REPORT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("filename | faces_detected | detection_score | embedding_dimension | valid")
    print("-" * 82)
    for row in rows:
        print(
            f"{row['filename']} | {row['faces_detected']} | "
            f"{row['detection_score']} | {row['embedding_dimension']} | "
            f"{str(row['valid']).upper()}"
        )
    print()
    print(f"Images scanned: {len(rows)}")
    print(f"Valid images: {sum(bool(row['valid']) for row in rows)}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()