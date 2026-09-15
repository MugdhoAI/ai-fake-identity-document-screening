"""Diagnose ArcFace similarity among selected Identity V2 portraits."""

from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "datasets" / "identity_v2" / "source_faces"
SELECTION_PATH = ROOT / "reports" / "identity_v2_identity_selection.csv"
ALL_PAIRS_PATH = ROOT / "reports" / "identity_v2_all_pair_similarities.csv"
CONFUSING_PAIRS_PATH = ROOT / "reports" / "identity_v2_confusing_pairs.csv"
CONFUSING_THRESHOLD = 0.60


def selected_paths() -> list[Path]:
    with SELECTION_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = sorted(row["filename"] for row in rows if row.get("selected", "").upper() == "TRUE")
    if len(names) != 90 or len(set(names)) != 90:
        raise RuntimeError(f"Expected 90 unique selected identities, found {len(names)}")
    paths = [SOURCE_DIR / name for name in names]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Selected source portraits missing: {missing}")
    return paths


def load_insightface() -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def extract_embedding(app: FaceAnalysis, path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Unreadable image: {path.name}")
    faces = app.get(image)
    if len(faces) != 1:
        raise RuntimeError(f"Expected exactly one face in {path.name}, found {len(faces)}")
    embedding = np.asarray(faces[0].embedding, dtype=np.float32)
    norm = float(np.linalg.norm(embedding))
    if embedding.size != 512 or not np.isfinite(embedding).all() or norm == 0:
        raise RuntimeError(f"Invalid 512-D embedding in {path.name}")
    return embedding / norm


def write_reports(names: list[str], similarities: np.ndarray) -> list[tuple[str, str, float]]:
    pairs = [
        (names[left], names[right], float(similarities[left, right]))
        for left, right in combinations(range(len(names)), 2)
    ]
    pairs.sort(key=lambda pair: (-pair[2], pair[0], pair[1]))
    ALL_PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ALL_PAIRS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["identity_a", "identity_b", "cosine_similarity"])
        writer.writerows(pairs)
    confusing = [pair for pair in pairs if pair[2] >= CONFUSING_THRESHOLD]
    with CONFUSING_PAIRS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["identity_a", "identity_b", "cosine_similarity"])
        writer.writerows(confusing)
    return pairs


def main() -> None:
    paths = selected_paths()
    names = [path.name for path in paths]
    print("IDENTITY V2 SELECTED-PAIR ARCFACE DIAGNOSTIC")
    print(f"Selection manifest: {SELECTION_PATH}")
    print(f"Selected identities: {len(names)}")
    print("InsightFace: buffalo_l, CPUExecutionProvider, det_size=(640, 640)")
    app = load_insightface()
    embeddings = np.asarray([extract_embedding(app, path) for path in paths], dtype=np.float32)
    similarities = embeddings @ embeddings.T
    pairs = write_reports(names, similarities)
    values = np.asarray([pair[2] for pair in pairs], dtype=np.float64)

    print()
    print("Top 30 most similar identity pairs:")
    print("identity_a | identity_b | cosine_similarity")
    print("-" * 60)
    for identity_a, identity_b, similarity in pairs[:30]:
        print(f"{identity_a} | {identity_b} | {similarity:.6f}")

    lookup = {name: index for index, name in enumerate(names)}
    manual_a = "collage_image_1_01.png"
    manual_b = "collage_image_1_02.png"
    manual_c = "collage_image_1_03.png"
    print()
    print("Manual B-C diagnostic cases:")
    print(f"B-C cosine similarity: {similarities[lookup[manual_b], lookup[manual_c]]:.6f}")
    print(f"A-B cosine similarity: {similarities[lookup[manual_a], lookup[manual_b]]:.6f}")
    print(f"A-C cosine similarity: {similarities[lookup[manual_a], lookup[manual_c]]:.6f}")
    print()
    print("All different-identity pair statistics:")
    print(f"Mean similarity: {np.mean(values):.6f}")
    print(f"Median similarity: {np.median(values):.6f}")
    print(f"Maximum similarity: {np.max(values):.6f}")
    print(f"95th percentile similarity: {np.percentile(values, 95):.6f}")
    for threshold in (0.60, 0.65, 0.70, 0.75):
        print(f"Number of pairs >= {threshold:.2f}: {int(np.sum(values >= threshold))}")
    print(f"All-pairs report: {ALL_PAIRS_PATH}")
    print(f"Confusing-pairs report: {CONFUSING_PAIRS_PATH}")


if __name__ == "__main__":
    main()