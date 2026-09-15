"""Propose a 90-identity V2 selection without changing existing inputs."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "datasets" / "identity_v2" / "source_faces"
SELECTION_PATH = ROOT / "reports" / "identity_v2_identity_selection.csv"
CLEAN_PATH = ROOT / "reports" / "identity_v2_clean_selection_proposed.csv"
PROPOSED_PATH = ROOT / "reports" / "identity_v2_clean_90_selection_proposed.csv"
SUMMARY_PATH = ROOT / "reports" / "identity_v2_clean_90_pair_summary.csv"
THRESHOLD = 0.60


def load_manifest() -> tuple[list[str], dict[str, bool]]:
    with SELECTION_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    original = {
        row["filename"]: row.get("selected", "").upper() == "TRUE"
        for row in rows
    }
    if len(original) != 106 or sum(original.values()) != 90:
        raise RuntimeError(
            f"Expected the current 106-row manifest with 90 selected identities; "
            f"found {len(original)} rows and {sum(original.values())} selected"
        )
    missing = [name for name in original if not (SOURCE_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Manifest source images missing: {missing}")
    return sorted(original), original


def load_survivors() -> set[str]:
    with CLEAN_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    survivors = {
        row["filename"]
        for row in rows
        if row.get("proposed_selected", "").upper() == "TRUE"
    }
    if len(survivors) != 75:
        raise RuntimeError(f"Expected 75 conflict-cleaning survivors, found {len(survivors)}")
    return survivors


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


def max_similarity(name: str, selected: set[str], embeddings: dict[str, np.ndarray]) -> float:
    other_names = [candidate for candidate in selected if candidate != name]
    if not other_names:
        return 0.0
    return max(float(np.dot(embeddings[name], embeddings[other])) for other in other_names)


def choose_replacements(
    survivors: set[str], candidates: set[str], embeddings: dict[str, np.ndarray]
) -> tuple[set[str], list[tuple[str, float]]]:
    selected = set(survivors)
    chosen: list[tuple[str, float]] = []
    while candidates and len(selected) < 90:
        scored = sorted(
            ((max_similarity(name, selected, embeddings), name) for name in candidates),
            key=lambda item: (item[0], item[1]),
        )
        similarity, name = scored[0]
        if similarity >= THRESHOLD:
            break
        selected.add(name)
        candidates.remove(name)
        chosen.append((name, similarity))
    return selected, chosen


def write_reports(
    names: list[str], original: dict[str, bool], survivors: set[str],
    replacements: list[tuple[str, float]], selected: set[str],
    embeddings: dict[str, np.ndarray],
) -> dict[str, float]:
    replacement_names = {name for name, _ in replacements}
    with PROPOSED_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "filename", "source", "original_selected", "replacement",
            "max_similarity_to_selected", "proposed_selected", "reason",
        ])
        for name in names:
            final_max = max_similarity(name, selected, embeddings)
            if name in survivors:
                source = "retained"
                replacement = False
                reason = "survived existing conflict-cleaning proposal"
            elif name in replacement_names:
                source = "replacement_candidate"
                replacement = True
                reason = "selected by lowest maximum similarity to current selection"
            elif original[name]:
                source = "original_selected_excluded"
                replacement = False
                reason = "excluded by existing conflict-cleaning proposal"
            else:
                source = "unused_candidate"
                replacement = False
                reason = "not selected; replacement target reached or similarity was too high"
            writer.writerow([
                name,
                source,
                str(original[name]).upper(),
                str(replacement).upper(),
                f"{final_max:.6f}",
                str(name in selected).upper(),
                reason,
            ])

    final_names = sorted(selected)
    matrix = np.asarray([embeddings[name] for name in final_names], dtype=np.float32)
    values = matrix @ matrix.T
    pair_values = np.asarray([
        float(values[left, right])
        for left in range(len(final_names))
        for right in range(left + 1, len(final_names))
    ])
    summary = {
        "total_identities": len(final_names),
        "total_pairs": len(pair_values),
        "mean_similarity": float(np.mean(pair_values)),
        "median_similarity": float(np.median(pair_values)),
        "maximum_similarity": float(np.max(pair_values)),
        "pairs_ge_060": int(np.sum(pair_values >= 0.60)),
        "pairs_ge_065": int(np.sum(pair_values >= 0.65)),
        "pairs_ge_070": int(np.sum(pair_values >= 0.70)),
        "pairs_ge_075": int(np.sum(pair_values >= 0.75)),
    }
    with SUMMARY_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        writer.writerows(summary.items())
    return summary


def main() -> None:
    names, original = load_manifest()
    survivors = load_survivors()
    candidate_names = {name for name in names if not original[name]}
    print("IDENTITY V2 CLEAN 90 SELECTION PROPOSAL")
    print(f"Current manifest: {SELECTION_PATH}")
    print(f"Existing clean proposal: {CLEAN_PATH}")
    print(f"Original selected identities: {sum(original.values())}")
    print(f"Clean identities retained: {len(survivors)}")
    print(f"Replacement candidates available: {len(candidate_names)}")
    print("Loading Buffalo_L with CPUExecutionProvider and det_size=(640, 640)...")
    app = load_insightface()
    embeddings = {
        name: extract_embedding(app, SOURCE_DIR / name)
        for name in names
    }
    selected, replacements = choose_replacements(survivors, set(candidate_names), embeddings)
    summary = write_reports(
        names, original, survivors, replacements, selected, embeddings
    )
    print(f"Replacements selected: {len(replacements)}")
    print(f"Final proposed identities: {summary['total_identities']}")
    print(f"Maximum cross-identity similarity: {summary['maximum_similarity']:.6f}")
    print(f"Pairs >= 0.60: {summary['pairs_ge_060']}")
    print()
    print("Replacement list:")
    for name, similarity in replacements:
        print(f"  {name}: max similarity to selection {similarity:.6f}")
    print()
    print(f"Proposed manifest: {PROPOSED_PATH}")
    print(f"Pair summary: {SUMMARY_PATH}")
    if len(selected) != 90:
        print(f"Additional candidates needed: {90 - len(selected)}")


if __name__ == "__main__":
    main()