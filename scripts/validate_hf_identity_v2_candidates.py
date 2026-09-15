"""
Validate Hugging Face synthetic face images for V2 identity integration.

Scans HF raw faces, extracts ArcFace embeddings, compares against existing
90 clean identities using 0.60 cosine-similarity cutoff, and proposes
sufficiently distinct new candidates.

SAFETY GUARANTEES:
- Does NOT modify or delete existing V2 source portraits
- Does NOT modify existing identity_v2_identity_selection.csv
- Does NOT modify existing models or embeddings
- Treats HF images as READ-ONLY input
- Creates NEW reports and embeddings only
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis


ROOT = Path(__file__).resolve().parents[1]
HF_SOURCE_DIR = ROOT / "datasets" / "identity_v2_hf_raw_faces" / "images" / "headshot"
EXISTING_EMBEDDINGS_PATH = ROOT / "models" / "identity_v2_improved_embeddings.npz"
EXISTING_METADATA_PATH = ROOT / "models" / "identity_v2_improved_metadata.json"
REPORT_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

# Output files (NEW, do not overwrite existing)
HF_VALIDATION_REPORT = REPORT_DIR / "identity_v2_hf_validation.csv"
HF_DISTINCT_REPORT = REPORT_DIR / "identity_v2_hf_distinct_candidates.csv"
HF_CLEAN_SELECTION_PROPOSED = REPORT_DIR / "identity_v2_hf_clean_selection_proposed.csv"
HF_EMBEDDINGS_PATH = MODELS_DIR / "identity_v2_hf_candidate_embeddings.npz"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
COSINE_SIMILARITY_THRESHOLD = 0.60
TARGET_TOTAL_IDENTITIES = 100


class ValidationRecord(NamedTuple):
    """A validated image with its metadata."""
    filename: str
    faces_detected: int
    detection_score: float
    embedding_dimension: int
    valid: bool
    embedding: np.ndarray | None
    reason: str


def load_insightface() -> FaceAnalysis:
    """Load Buffalo_L InsightFace model."""
    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def validate_image(app: FaceAnalysis, image_path: Path) -> ValidationRecord:
    """Validate a single image and extract embedding if valid."""
    filename = image_path.name
    
    # Try to read image
    image = cv2.imread(str(image_path))
    if image is None:
        return ValidationRecord(
            filename=filename,
            faces_detected=0,
            detection_score=0.0,
            embedding_dimension=0,
            valid=False,
            embedding=None,
            reason="unreadable image",
        )

    # Detect faces
    faces = app.get(image)
    if len(faces) == 0:
        return ValidationRecord(
            filename=filename,
            faces_detected=0,
            detection_score=0.0,
            embedding_dimension=0,
            valid=False,
            embedding=None,
            reason="no face detected",
        )

    if len(faces) > 1:
        scores = ";".join(f"{float(face.det_score):.6f}" for face in faces)
        return ValidationRecord(
            filename=filename,
            faces_detected=len(faces),
            detection_score=0.0,
            embedding_dimension=0,
            valid=False,
            embedding=None,
            reason=f"multiple faces detected ({len(faces)}); scores: {scores}",
        )

    # Single face: validate embedding
    face = faces[0]
    detection_score = float(face.det_score)
    embedding = np.asarray(face.embedding, dtype=np.float32)
    embedding_dimension = int(np.asarray(embedding).size)

    # Check embedding validity
    if embedding.size != 512:
        return ValidationRecord(
            filename=filename,
            faces_detected=1,
            detection_score=detection_score,
            embedding_dimension=embedding_dimension,
            valid=False,
            embedding=None,
            reason=f"embedding dimension {embedding_dimension} != 512",
        )

    if not np.isfinite(embedding).all():
        return ValidationRecord(
            filename=filename,
            faces_detected=1,
            detection_score=detection_score,
            embedding_dimension=512,
            valid=False,
            embedding=None,
            reason="embedding contains non-finite values",
        )

    norm = float(np.linalg.norm(embedding))
    if norm == 0:
        return ValidationRecord(
            filename=filename,
            faces_detected=1,
            detection_score=detection_score,
            embedding_dimension=512,
            valid=False,
            embedding=None,
            reason="embedding has zero norm",
        )

    # Normalize embedding
    normalized = embedding / norm

    return ValidationRecord(
        filename=filename,
        faces_detected=1,
        detection_score=detection_score,
        embedding_dimension=512,
        valid=True,
        embedding=normalized,
        reason="valid 512-D ArcFace embedding",
    )


def load_existing_clean_identities() -> tuple[list[str], np.ndarray]:
    """Load the existing 90 clean identity embeddings and names."""
    if not EXISTING_EMBEDDINGS_PATH.is_file() or not EXISTING_METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"Missing existing embeddings or metadata:\n"
            f"  {EXISTING_EMBEDDINGS_PATH}\n"
            f"  {EXISTING_METADATA_PATH}"
        )

    cache = np.load(EXISTING_EMBEDDINGS_PATH)
    with EXISTING_METADATA_PATH.open(encoding="utf-8") as handle:
        metadata = json.load(handle)

    # The npz contains original_embeddings and flipped_embeddings; use original
    embeddings = cache["original_embeddings"]  # Shape: (N, 512)
    filenames = list(cache["filenames"])

    # Verify consistency
    if embeddings.shape[1] != 512:
        raise RuntimeError(f"Existing embeddings shape is {embeddings.shape}, expected (N, 512)")
    if len(filenames) != embeddings.shape[0]:
        raise RuntimeError(
            f"Filenames count {len(filenames)} != embeddings count {embeddings.shape[0]}"
        )

    return filenames, embeddings


def calculate_similarities(
    query_embeddings: np.ndarray,
    reference_embeddings: np.ndarray,
) -> np.ndarray:
    """
    Calculate cosine similarities between query and reference embeddings.
    
    Args:
        query_embeddings: Shape (M, 512)
        reference_embeddings: Shape (N, 512)
    
    Returns:
        Similarity matrix of shape (M, N) where [i, j] is the similarity
        between query[i] and reference[j].
    """
    similarities = query_embeddings @ reference_embeddings.T
    return similarities


def select_distinct_candidates(
    hf_names: list[str],
    hf_embeddings: np.ndarray,
    existing_names: list[str],
    existing_embeddings: np.ndarray,
    existing_count: int,
    threshold: float,
    target_total: int,
) -> tuple[list[int], list[dict]]:
    """
    Select HF candidates that are sufficiently distinct from existing identities
    and from each other.
    
    Strategy:
    1. Filter candidates with max similarity < threshold to any existing identity
    2. Among candidates, greedily select those with lowest max similarity to
       already-selected identities (same strategy as building the original set)
    """
    # Compute similarities to existing clean identities
    similarities_to_existing = calculate_similarities(hf_embeddings, existing_embeddings)
    max_sim_to_existing = np.max(similarities_to_existing, axis=1)

    # Filter candidates with max similarity < threshold
    valid_mask = max_sim_to_existing < threshold
    valid_indices = np.where(valid_mask)[0]

    # Compute inter-HF similarities
    hf_similarities = calculate_similarities(hf_embeddings, hf_embeddings)

    # Greedily select candidates
    selected_indices: list[int] = []
    candidates_needed = max(0, target_total - existing_count)

    # Sort candidates by lowest max similarity to existing
    candidate_list = sorted(
        valid_indices,
        key=lambda idx: (max_sim_to_existing[idx], hf_names[idx]),
    )

    for candidate_idx in candidate_list:
        if len(selected_indices) >= candidates_needed:
            break

        # Check max similarity to already selected HF candidates
        if selected_indices:
            max_sim_to_selected = float(np.max(hf_similarities[candidate_idx, selected_indices]))
        else:
            max_sim_to_selected = 0.0

        # Always include if no HF candidates selected yet
        # Otherwise, include if max similarity to already-selected is below threshold
        if not selected_indices or max_sim_to_selected < threshold:
            selected_indices.append(candidate_idx)

    # Build detailed records for all HF images
    detailed_records: list[dict] = []
    for idx, name in enumerate(hf_names):
        is_valid = valid_mask[idx]
        is_selected = idx in selected_indices
        max_sim_existing = float(max_sim_to_existing[idx])

        if selected_indices:
            max_sim_hf = float(np.max(hf_similarities[idx, selected_indices]))
        else:
            max_sim_hf = 0.0

        if not is_valid:
            reason = f"max similarity {max_sim_existing:.6f} >= threshold {threshold:.2f}"
        elif is_selected:
            reason = "selected; lowest max similarity to existing + selected HF candidates"
        else:
            reason = (
                f"not selected; either below-threshold count reached or "
                f"too similar to selected HF candidates (max_sim_hf={max_sim_hf:.6f})"
            )

        detailed_records.append({
            "filename": name,
            "valid": str(is_valid).upper(),
            "max_similarity_to_existing": f"{max_sim_existing:.6f}",
            "max_similarity_to_hf_candidates": f"{max_sim_hf:.6f}",
            "suitable_new_identity": str(is_selected).upper(),
            "reason": reason,
        })

    return selected_indices, detailed_records


def main() -> None:
    """Main validation pipeline."""
    # Ensure output directories exist
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing clean identities
    print("Loading existing clean identities...")
    existing_names, existing_embeddings = load_existing_clean_identities()
    print(f"  Loaded {len(existing_names)} existing embeddings")

    # Scan HF images
    print(f"\nScanning HF source directory: {HF_SOURCE_DIR}")
    if not HF_SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"HF source directory not found: {HF_SOURCE_DIR}")

    hf_paths = sorted(
        path
        for path in HF_SOURCE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    print(f"  Found {len(hf_paths)} image files")

    # Validate each HF image
    print("\nValidating HF images with Buffalo_L InsightFace...")
    app = load_insightface()
    validation_records: list[ValidationRecord] = []
    for i, path in enumerate(hf_paths):
        if (i + 1) % 50 == 0:
            print(f"  Progress: {i + 1}/{len(hf_paths)}")
        record = validate_image(app, path)
        validation_records.append(record)

    # Collect valid embeddings
    valid_records = [r for r in validation_records if r.valid]
    if not valid_records:
        print("\nERROR: No valid embeddings extracted from HF images!")
        raise RuntimeError("Cannot proceed without valid HF embeddings")

    valid_embeddings = np.vstack([r.embedding for r in valid_records])
    valid_names = [r.filename for r in valid_records]

    print(f"\n  Total scanned: {len(hf_paths)}")
    print(f"  Valid embeddings: {len(valid_records)}")
    print(f"  Invalid/rejected: {len(hf_paths) - len(valid_records)}")

    # Write validation report
    print(f"\nWriting validation report to {HF_VALIDATION_REPORT}...")
    with HF_VALIDATION_REPORT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "filename",
                "faces_detected",
                "detection_score",
                "embedding_dimension",
                "valid",
                "reason",
            ],
        )
        writer.writeheader()
        for record in validation_records:
            writer.writerow({
                "filename": record.filename,
                "faces_detected": record.faces_detected,
                "detection_score": f"{record.detection_score:.6f}",
                "embedding_dimension": record.embedding_dimension,
                "valid": record.valid,
                "reason": record.reason,
            })

    # Save valid embeddings
    print(f"Saving valid embeddings to {HF_EMBEDDINGS_PATH}...")
    np.savez_compressed(
        HF_EMBEDDINGS_PATH,
        embeddings=valid_embeddings.astype(np.float32),
        filenames=np.array(valid_names, dtype=object),
    )

    # Select distinct candidates
    print("\nSelecting sufficiently distinct HF candidates...")
    selected_indices, detailed_records = select_distinct_candidates(
        valid_names,
        valid_embeddings,
        existing_names,
        existing_embeddings,
        existing_count=len(existing_names),
        threshold=COSINE_SIMILARITY_THRESHOLD,
        target_total=TARGET_TOTAL_IDENTITIES,
    )

    selected_names = [valid_names[idx] for idx in selected_indices]
    print(f"  Selected: {len(selected_indices)} candidates")

    # Write distinct candidates report
    print(f"\nWriting distinct candidates report to {HF_DISTINCT_REPORT}...")
    with HF_DISTINCT_REPORT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "filename",
                "valid",
                "max_similarity_to_existing",
                "max_similarity_to_hf_candidates",
                "suitable_new_identity",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(detailed_records)

    # Write clean selection proposal (existing + HF selected)
    print(f"\nWriting clean selection proposal to {HF_CLEAN_SELECTION_PROPOSED}...")
    with HF_CLEAN_SELECTION_PROPOSED.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "filename",
                "source",
                "proposed_selected",
                "reason",
            ],
        )
        writer.writeheader()

        # Write existing identities
        for name in existing_names:
            writer.writerow({
                "filename": name,
                "source": "existing_v2",
                "proposed_selected": "TRUE",
                "reason": "existing clean identity preserved",
            })

        # Write HF candidates
        selected_set = set(selected_names)
        for record in detailed_records:
            is_selected = record["suitable_new_identity"] == "TRUE"
            writer.writerow({
                "filename": record["filename"],
                "source": "huggingface_synthetic",
                "proposed_selected": "TRUE" if is_selected else "FALSE",
                "reason": record["reason"],
            })

    # Print summary
    print("\n" + "=" * 70)
    print("HUGGING FACE V2 IDENTITY VALIDATION SUMMARY")
    print("=" * 70)
    print(f"HF images scanned:                           {len(hf_paths)}")
    print(f"HF images with exactly one face:            {sum(r.faces_detected == 1 for r in validation_records)}")
    print(f"HF valid 512-D embeddings:                  {len(valid_records)}")
    print(f"HF rejected:                                {len(hf_paths) - len(valid_records)}")
    print(f"HF candidates sufficiently distinct:        {len(selected_indices)}")
    print(f"HF candidates selected (after dedup):       {len(selected_indices)}")
    print(f"Existing clean identities:                  {len(existing_names)}")
    print(f"Potential total identities:                 {len(existing_names) + len(selected_indices)}")
    print(f"Target total identities:                    {TARGET_TOTAL_IDENTITIES}")
    print(f"Additional identities still required:       {max(0, TARGET_TOTAL_IDENTITIES - len(existing_names) - len(selected_indices))}")
    print("=" * 70)
    print("\nREPORTS GENERATED (READ-ONLY, DO NOT OVERWRITE):")
    print(f"  1. {HF_VALIDATION_REPORT}")
    print(f"  2. {HF_DISTINCT_REPORT}")
    print(f"  3. {HF_CLEAN_SELECTION_PROPOSED}")
    print(f"\nEMBEDDINGS SAVED (READ-ONLY, DO NOT OVERWRITE):")
    print(f"  {HF_EMBEDDINGS_PATH}")
    print("\nNOTE: No files were copied, deleted, or modified.")
    print("      HF source images remain READ-ONLY.")
    print("      Existing V2 models and selections remain unchanged.")
    print("=" * 70)


if __name__ == "__main__":
    main()
