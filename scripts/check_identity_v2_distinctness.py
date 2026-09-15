"""Check V2 source portraits for ArcFace near-duplicates and select identities."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "datasets" / "identity_v2" / "source_faces"
REPORT_DIR = ROOT / "reports"
PAIR_REPORT = REPORT_DIR / "identity_v2_arcface_near_duplicates.csv"
SELECTION_REPORT = REPORT_DIR / "identity_v2_identity_selection.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_THRESHOLD = 0.75


def load_app() -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def get_embedding(app: FaceAnalysis, path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path))
    if image is None:
        return None
    faces = app.get(image)
    if len(faces) != 1:
        return None
    embedding = np.asarray(faces[0].embedding, dtype=np.float32)
    norm = float(np.linalg.norm(embedding))
    if embedding.size != 512 or not np.isfinite(embedding).all() or norm == 0:
        return None
    return embedding / norm


def select_identities(
    names: list[str], similarities: np.ndarray, threshold: float, target: int
) -> tuple[list[int], list[int]]:
    original = [index for index, name in enumerate(names) if name.startswith("face_")]
    selected = original[:]
    remaining = [index for index in range(len(names)) if index not in selected]

    while remaining and len(selected) < target:
        candidate = min(
            remaining,
            key=lambda index: (
                max((similarities[index, chosen] for chosen in selected), default=0.0),
                names[index],
            ),
        )
        max_similarity = max(
            (similarities[candidate, chosen] for chosen in selected), default=0.0
        )
        if max_similarity >= threshold:
            break
        selected.append(candidate)
        remaining.remove(candidate)

    return selected, remaining


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--target", type=int, default=100)
    args = parser.parse_args()

    paths = sorted(
        path
        for path in SOURCE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    app = load_app()
    names: list[str] = []
    embeddings: list[np.ndarray] = []
    invalid: list[str] = []
    for path in paths:
        embedding = get_embedding(app, path)
        if embedding is None:
            invalid.append(path.name)
            continue
        names.append(path.name)
        embeddings.append(embedding)

    matrix = np.vstack(embeddings) if embeddings else np.empty((0, 512), dtype=np.float32)
    similarities = matrix @ matrix.T
    pairs: list[tuple[str, str, float, str]] = []
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            similarity = float(similarities[left, right])
            if similarity >= args.threshold:
                reason = (
                    f"cosine similarity {similarity:.6f} >= threshold "
                    f"{args.threshold:.2f}; review as a possible near-duplicate"
                )
                pairs.append((names[left], names[right], similarity, reason))

    selected, unselected = select_identities(
        names, similarities, args.threshold, args.target
    )
    selected_set = set(selected)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with PAIR_REPORT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_a", "image_b", "cosine_similarity", "reason"])
        writer.writerows(pairs)

    with SELECTION_REPORT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "selected", "selection_reason"])
        for index, name in enumerate(names):
            if index in selected_set:
                reason = "selected; existing face preserved" if name.startswith("face_") else "selected; lowest maximum similarity to selected set"
            else:
                reason = "not selected; target reached" if len(selected) >= args.target else "not selected; too similar to selected set"
            writer.writerow([name, str(index in selected_set).upper(), reason])
        for name in invalid:
            writer.writerow([name, "FALSE", "invalid or unreadable; excluded from selection"])

    print("IDENTITY V2 ARCFACE DISTINCTNESS")
    print(f"Valid embeddings: {len(names)}")
    print(f"Invalid/unreadable: {len(invalid)}")
    print(f"Near-duplicate pairs (similarity >= {args.threshold:.2f}): {len(pairs)}")
    print(f"Selected identities: {len(selected)}")
    print(f"Additional candidates needed: {max(0, args.target - len(selected))}")
    if pairs:
        print("Near-duplicate pairs:")
        for image_a, image_b, similarity, _ in pairs:
            print(f"  {image_a} <-> {image_b}: {similarity:.6f}")
    print(f"Pair report: {PAIR_REPORT}")
    print(f"Selection report: {SELECTION_REPORT}")


if __name__ == "__main__":
    main()