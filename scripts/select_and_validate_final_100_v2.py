#!/usr/bin/env python3
"""
Identity Impersonation Detection V2 - 100-Identity Selection & Validation Pipeline.

Deterministic greedy selection from 628 candidates (source portraits + HF synthetic),
independent revalidation of copied images via Buffalo_L, full 4,950 pairwise distinctness
verification (< 0.60 ceiling), and generation of embeddings cache and audit reports.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

SOURCE_V2_DIR = DATASETS / "identity_v2" / "source_faces"
HF_SOURCE_DIR = DATASETS / "identity_v2_hf_raw_faces" / "images" / "headshot"
HF_EMBEDDINGS_NPZ = MODELS / "identity_v2_hf_candidate_embeddings.npz"

FINAL_FACES_DIR = DATASETS / "identity_v2" / "final_100_faces_v2"
SELECTION_REPORT = REPORTS / "identity_v2_final_100_selection_v2.csv"
VALIDATION_REPORT = REPORTS / "identity_v2_final_100_validation_v2.csv"
ALL_PAIRS_REPORT = REPORTS / "identity_v2_final_100_all_pairs_v2.csv"
EMBEDDINGS_CACHE = MODELS / "identity_v2_final_100_embeddings_v2.npz"
METADATA_REPORT = REPORTS / "identity_v2_final_100_metadata_v2.json"

TARGET_COUNT = 100
SIMILARITY_THRESHOLD = 0.60


def load_insightface() -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def extract_face_data(app: FaceAnalysis, image_path: Path) -> dict | None:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    faces = app.get(img)
    if len(faces) != 1:
        return None
    face = faces[0]
    raw_emb = np.asarray(face.embedding, dtype=np.float32)
    norm = float(np.linalg.norm(raw_emb))
    if raw_emb.size != 512 or not np.isfinite(raw_emb).all() or norm == 0:
        return None
    normed_emb = (raw_emb / norm).astype(np.float32)
    det_score = float(face.det_score) if hasattr(face, "det_score") else 1.0
    return {
        "embedding": normed_emb,
        "det_score": det_score,
        "faces_detected": 1,
    }


def compute_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


def collect_all_candidates(app: FaceAnalysis) -> list[dict]:
    candidates = []

    # 1. Source faces
    print(f"Scanning source faces from {SOURCE_V2_DIR}...")
    source_files = sorted(
        [p for p in SOURCE_V2_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    )
    for p in source_files:
        data = extract_face_data(app, p)
        if data is not None:
            candidates.append({
                "filename": p.name,
                "source": "existing_v2",
                "source_path": str(p),
                "embedding": data["embedding"],
                "det_score": data["det_score"],
            })
    print(f"  Valid source face candidates: {len(candidates)}")

    # 2. HF raw faces
    print(f"Scanning HF raw faces from {HF_SOURCE_DIR}...")
    # Load from cache if available or scan directly
    hf_cache_map = {}
    if HF_EMBEDDINGS_NPZ.is_file():
        hfdata = np.load(HF_EMBEDDINGS_NPZ, allow_pickle=True)
        for name, emb in zip(hfdata["filenames"], hfdata["embeddings"]):
            norm = np.linalg.norm(emb)
            if norm > 0 and np.isfinite(emb).all():
                hf_cache_map[str(name)] = (emb / norm).astype(np.float32)

    hf_files = sorted(
        [p for p in HF_SOURCE_DIR.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    )
    valid_hf = 0
    for p in hf_files:
        emb = hf_cache_map.get(p.name)
        det_score = 1.0
        if emb is None:
            data = extract_face_data(app, p)
            if data is not None:
                emb = data["embedding"]
                det_score = data["det_score"]
        if emb is not None:
            valid_hf += 1
            candidates.append({
                "filename": p.name,
                "source": "huggingface",
                "source_path": str(p),
                "embedding": emb,
                "det_score": det_score,
            })
    print(f"  Valid HF candidates: {valid_hf}")
    print(f"  Total candidate pool: {len(candidates)}")
    return candidates


def run_greedy_selection(candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    all_embs = np.stack([c["embedding"] for c in candidates], axis=0)
    sim_matrix = all_embs @ all_embs.T

    # Find the most isolated seed candidate (lowest average similarity across all other candidates)
    mean_sims = np.array([
        np.mean(np.concatenate([sim_matrix[i, :i], sim_matrix[i, i+1:]]))
        for i in range(len(candidates))
    ])
    first_idx = int(np.argmin(mean_sims))

    selected_indices = [first_idx]
    remaining_indices = [i for i in range(len(candidates)) if i != first_idx]

    selected_records = [{
        "identity_id": f"identity_001",
        "filename": candidates[first_idx]["filename"],
        "source": candidates[first_idx]["source"],
        "source_path": candidates[first_idx]["source_path"],
        "max_similarity_to_selected": 0.0,
        "selection_reason": "seed identity (lowest average cross-similarity to candidate pool)",
        "candidate_idx": first_idx,
    }]

    while len(selected_indices) < TARGET_COUNT and remaining_indices:
        scores = []
        for idx in remaining_indices:
            sims = sim_matrix[idx, selected_indices]
            max_sim = float(np.max(sims))
            scores.append((max_sim, candidates[idx]["filename"], idx))

        scores.sort(key=lambda item: (item[0], item[1]))
        best_max_sim, best_filename, best_idx = scores[0]

        if best_max_sim >= SIMILARITY_THRESHOLD:
            print(f"Stopping selection: lowest max similarity {best_max_sim:.6f} >= {SIMILARITY_THRESHOLD}")
            break

        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)

        selected_records.append({
            "identity_id": f"identity_{len(selected_indices):03d}",
            "filename": candidates[best_idx]["filename"],
            "source": candidates[best_idx]["source"],
            "source_path": candidates[best_idx]["source_path"],
            "max_similarity_to_selected": best_max_sim,
            "selection_reason": f"selected by lowest max similarity to current selection ({best_max_sim:.6f})",
            "candidate_idx": best_idx,
        })

    # Prepare rejected records
    rejected_records = []
    for idx in remaining_indices:
        sims = sim_matrix[idx, selected_indices]
        max_sim = float(np.max(sims))
        reason = (
            "target count 100 reached"
            if len(selected_indices) >= TARGET_COUNT
            else f"similarity to selection {max_sim:.6f} >= {SIMILARITY_THRESHOLD}"
        )
        rejected_records.append({
            "filename": candidates[idx]["filename"],
            "source": candidates[idx]["source"],
            "source_path": candidates[idx]["source_path"],
            "max_similarity_to_selected": max_sim,
            "rejected_reason": reason,
        })

    return selected_records, rejected_records


def copy_selected_images(selected_records: list[dict]) -> list[Path]:
    if FINAL_FACES_DIR.exists():
        shutil.rmtree(FINAL_FACES_DIR)
    FINAL_FACES_DIR.mkdir(parents=True, exist_ok=True)

    dest_paths = []
    for rec in selected_records:
        src = Path(rec["source_path"])
        dst = FINAL_FACES_DIR / f"{rec['identity_id']}_{rec['source']}_{rec['filename']}"
        shutil.copy2(src, dst)
        rec["final_copied_path"] = str(dst)
        rec["final_copied_filename"] = dst.name
        dest_paths.append(dst)

    if len(dest_paths) != TARGET_COUNT:
        raise RuntimeError(f"Expected {TARGET_COUNT} copied files, found {len(dest_paths)}")
    print(f"Copied exactly {len(dest_paths)} images to {FINAL_FACES_DIR}")
    return dest_paths


def independently_revalidate_and_cache(app: FaceAnalysis, selected_records: list[dict]) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    validation_rows = []
    original_embeddings = []
    flipped_embeddings = []

    print(f"Independently revalidating all {len(selected_records)} images from {FINAL_FACES_DIR} with Buffalo_L...")
    for rec in selected_records:
        img_path = Path(rec["final_copied_path"])
        if not img_path.is_file():
            raise FileNotFoundError(f"Copied file missing: {img_path}")

        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Unreadable copied image: {img_path.name}")

        # 1. Original face validation
        faces = app.get(img)
        if len(faces) != 1:
            raise RuntimeError(f"Revalidation failure: {img_path.name} detected {len(faces)} faces (expected exactly 1)")

        face = faces[0]
        emb = np.asarray(face.embedding, dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        if emb.size != 512 or not np.isfinite(emb).all() or norm == 0:
            raise RuntimeError(f"Revalidation failure: {img_path.name} produced invalid embedding")
        normed_orig = (emb / norm).astype(np.float32)

        # 2. Horizontally flipped view (for positive pair generation)
        flipped_img = cv2.flip(img, 1)
        flipped_faces = app.get(flipped_img)
        if len(flipped_faces) != 1:
            raise RuntimeError(f"Flipped revalidation failure: {img_path.name} detected {len(flipped_faces)} faces")
        f_emb = np.asarray(flipped_faces[0].embedding, dtype=np.float32)
        f_norm = float(np.linalg.norm(f_emb))
        if f_emb.size != 512 or not np.isfinite(f_emb).all() or f_norm == 0:
            raise RuntimeError(f"Flipped revalidation failure: {img_path.name} invalid embedding")
        normed_flip = (f_emb / f_norm).astype(np.float32)

        sha = compute_sha256(img_path)
        det_score = float(face.det_score) if hasattr(face, "det_score") else 1.0

        rec["sha256"] = sha
        rec["det_score"] = det_score

        original_embeddings.append(normed_orig)
        flipped_embeddings.append(normed_flip)

        validation_rows.append({
            "identity_id": rec["identity_id"],
            "filename": rec["final_copied_filename"],
            "original_filename": rec["filename"],
            "source": rec["source"],
            "faces_detected": 1,
            "detection_score": f"{det_score:.6f}",
            "embedding_dimension": 512,
            "normalized": "TRUE",
            "sha256": sha,
            "status": "PASS",
        })

    orig_matrix = np.stack(original_embeddings, axis=0)
    flip_matrix = np.stack(flipped_embeddings, axis=0)
    return orig_matrix, flip_matrix, validation_rows


def compute_all_pairs_and_verify(orig_matrix: np.ndarray, selected_records: list[dict]) -> tuple[dict, list[dict]]:
    sims = orig_matrix @ orig_matrix.T
    n = len(selected_records)
    pair_rows = []
    upper_vals = []

    for i in range(n):
        for j in range(i + 1, n):
            sim = float(sims[i, j])
            upper_vals.append(sim)
            pair_rows.append({
                "identity_i": selected_records[i]["identity_id"],
                "identity_j": selected_records[j]["identity_id"],
                "filename_i": selected_records[i]["final_copied_filename"],
                "filename_j": selected_records[j]["final_copied_filename"],
                "source_i": selected_records[i]["source"],
                "source_j": selected_records[j]["source"],
                "cosine_similarity": f"{sim:.6f}",
            })

    upper_arr = np.array(upper_vals, dtype=np.float32)
    stats = {
        "total_identities": n,
        "total_pairs": len(upper_arr),
        "minimum_similarity": float(np.min(upper_arr)),
        "maximum_similarity": float(np.max(upper_arr)),
        "mean_similarity": float(np.mean(upper_arr)),
        "median_similarity": float(np.median(upper_arr)),
        "percentile_95": float(np.percentile(upper_arr, 95)),
        "pairs_ge_060": int(np.sum(upper_arr >= 0.60)),
        "pairs_ge_065": int(np.sum(upper_arr >= 0.65)),
        "pairs_ge_070": int(np.sum(upper_arr >= 0.70)),
    }

    if stats["pairs_ge_060"] > 0 or stats["maximum_similarity"] >= SIMILARITY_THRESHOLD:
        raise RuntimeError(
            f"Distinctness check failed: maximum similarity {stats['maximum_similarity']:.6f} >= {SIMILARITY_THRESHOLD} "
            f"with {stats['pairs_ge_060']} pairs >= 0.60!"
        )

    return stats, pair_rows


def main():
    print("=" * 80)
    print("IDENTITY IMPERSONATION V2 - 100-IDENTITY SELECTION & VALIDATION")
    print("=" * 80)

    app = load_insightface()

    # Step 1: Collect candidates
    candidates = collect_all_candidates(app)

    # Step 2: Deterministic greedy diverse selection
    print("\nRunning greedy diverse selection algorithm...")
    selected_records, rejected_records = run_greedy_selection(candidates)
    if len(selected_records) != TARGET_COUNT:
        raise RuntimeError(f"Could not find 100 clean identities: selected {len(selected_records)}")
    print(f"Successfully selected {len(selected_records)} distinct identities!")

    # Step 3: Write selection report
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    with SELECTION_REPORT.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "identity_id",
            "filename",
            "source",
            "source_path",
            "max_similarity_to_selected",
            "selection_status",
            "reason",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in selected_records:
            writer.writerow({
                "identity_id": r["identity_id"],
                "filename": r["filename"],
                "source": r["source"],
                "source_path": r["source_path"],
                "max_similarity_to_selected": f"{r['max_similarity_to_selected']:.6f}",
                "selection_status": "SELECTED",
                "reason": r["selection_reason"],
            })
        for r in rejected_records:
            writer.writerow({
                "identity_id": "",
                "filename": r["filename"],
                "source": r["source"],
                "source_path": r["source_path"],
                "max_similarity_to_selected": f"{r['max_similarity_to_selected']:.6f}",
                "selection_status": "REJECTED",
                "reason": r["rejected_reason"],
            })
    print(f"Saved selection report to {SELECTION_REPORT}")

    # Step 4: Copy images into final_100_faces_v2/
    print("\nCopying selected source images into final directory...")
    copy_selected_images(selected_records)

    # Step 5: Independently revalidate every final image
    print("\nIndependently revalidating copied images...")
    orig_matrix, flip_matrix, validation_rows = independently_revalidate_and_cache(app, selected_records)

    with VALIDATION_REPORT.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "identity_id",
            "filename",
            "original_filename",
            "source",
            "faces_detected",
            "detection_score",
            "embedding_dimension",
            "normalized",
            "sha256",
            "status",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(validation_rows)
    print(f"Saved validation report to {VALIDATION_REPORT}")

    # Step 6: Compute all 4,950 pairs and verify distinctness
    print("\nComputing all 4,950 cross-identity pairs...")
    stats, pair_rows = compute_all_pairs_and_verify(orig_matrix, selected_records)

    with ALL_PAIRS_REPORT.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "identity_i",
            "identity_j",
            "filename_i",
            "filename_j",
            "source_i",
            "source_j",
            "cosine_similarity",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pair_rows)
    print(f"Saved all 4,950 pairs report to {ALL_PAIRS_REPORT}")

    # Step 7: Save embedding cache
    identity_ids = np.array([r["identity_id"] for r in selected_records])
    filenames = np.array([r["final_copied_filename"] for r in selected_records])
    sources = np.array([r["source"] for r in selected_records])

    np.savez_compressed(
        EMBEDDINGS_CACHE,
        identity_ids=identity_ids,
        filenames=filenames,
        sources=sources,
        embeddings=orig_matrix.astype(np.float32),
        flipped_embeddings=flip_matrix.astype(np.float32),
    )
    print(f"Saved embeddings cache to {EMBEDDINGS_CACHE}")

    # Step 8: Save metadata JSON
    source_breakdown = {}
    for r in selected_records:
        source_breakdown[r["source"]] = source_breakdown.get(r["source"], 0) + 1

    metadata = {
        "dataset_version": "V2_FINAL_100_V2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_identities": TARGET_COUNT,
        "pairwise_total_pairs": stats["total_pairs"],
        "pairwise_similarity_stats": stats,
        "source_breakdown": source_breakdown,
        "buffalo_l_config": {
            "model_name": "buffalo_l",
            "det_size": [640, 640],
            "providers": ["CPUExecutionProvider"],
            "embedding_dimension": 512,
            "normalized": True,
        },
        "acceptance_criteria": {
            "required_max_similarity": f"< {SIMILARITY_THRESHOLD}",
            "actual_max_similarity": stats["maximum_similarity"],
            "distinctness_passed": stats["maximum_similarity"] < SIMILARITY_THRESHOLD,
            "pairs_ge_060": stats["pairs_ge_060"],
        },
        "identities": [
            {
                "identity_id": r["identity_id"],
                "filename": r["final_copied_filename"],
                "original_filename": r["filename"],
                "source": r["source"],
                "sha256": r["sha256"],
                "detection_score": r["det_score"],
            }
            for r in selected_records
        ],
    }

    METADATA_REPORT.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved metadata to {METADATA_REPORT}")

    print("\n" + "=" * 80)
    print("V2 100-IDENTITY DATASET SELECTION & VALIDATION SUCCESSFUL")
    print(f"Total identities: {stats['total_identities']}/100")
    print(f"Source breakdown: {source_breakdown}")
    print(f"Maximum cross-identity similarity: {stats['maximum_similarity']:.6f} (< 0.60)")
    print(f"Minimum cross-identity similarity: {stats['minimum_similarity']:.6f}")
    print(f"Mean cross-identity similarity: {stats['mean_similarity']:.6f}")
    print(f"Median cross-identity similarity: {stats['median_similarity']:.6f}")
    print(f"95th percentile similarity: {stats['percentile_95']:.6f}")
    print(f"Pairs >= 0.60: {stats['pairs_ge_060']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
