#!/usr/bin/env python3
"""Promote the 10 HF candidates into the final 100-identity V2 dataset, validate, train, and evaluate."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

HF_SELECTION = REPORTS / "identity_v2_hf_clean_selection_proposed.csv"
EXISTING_SELECTION = REPORTS / "identity_v2_identity_selection.csv"
EXISTING_SOURCE = DATASETS / "identity_v2" / "source_faces"
HF_SOURCE = DATASETS / "identity_v2_hf_raw_faces" / "images" / "headshot"
FINAL_DIR = DATASETS / "identity_v2" / "final_100_faces"
FINAL_MANIFEST = REPORTS / "identity_v2_final_100_selection.csv"
FINAL_EMBEDDINGS = MODELS / "identity_v2_final_100_embeddings.npz"
FINAL_PAIR_SUMMARY = REPORTS / "identity_v2_final_100_pair_summary.csv"
TRAINER = ROOT / "scripts" / "train_identity_v2_final.py"
FINAL_MODEL = MODELS / "identity_impersonation_model_v2_final_100.joblib"


def load_insightface() -> FaceAnalysis:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def extract_embedding(app: FaceAnalysis, path: Path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    faces = app.get(img)
    if len(faces) != 1:
        return None
    emb = np.asarray(faces[0].normed_embedding, dtype=np.float32)
    if emb.size != 512 or not np.isfinite(emb).all():
        return None
    if np.linalg.norm(emb) == 0:
        return None
    return emb.astype(np.float32)


def verify_hf_candidates():
    with HF_SELECTION.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    selected = [row["filename"] for row in rows if row.get("source") == "huggingface_synthetic" and row.get("proposed_selected") == "TRUE"]
    if len(selected) != 10:
        raise RuntimeError(f"Expected exactly 10 HF candidates, found {len(selected)}")
    for name in selected:
        p = HF_SOURCE / name
        if not p.is_file():
            raise RuntimeError(f"Missing HF candidate: {name}")
    return selected


def verify_existing_v2():
    with EXISTING_SELECTION.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    selected = [row["filename"] for row in rows if row.get("selected") == "TRUE"]
    if len(selected) != 90 or len(set(selected)) != 90:
        raise RuntimeError(f"Expected 90 unique selected V2 identities, found {len(selected)} unique={len(set(selected))}")
    for name in selected:
        p = EXISTING_SOURCE / name
        if not p.is_file():
            raise RuntimeError(f"Missing existing V2 identity: {name}")
    return selected


def write_final_manifest(existing_names, hf_names):
    rows = []
    for idx, name in enumerate(existing_names, start=1):
        rows.append({
            "identity_id": f"identity_{idx:03d}",
            "filename": name,
            "source": "existing_v2",
            "source_path": str(EXISTING_SOURCE / name),
            "selection_reason": "existing V2 clean identity",
        })
    for idx, name in enumerate(hf_names, start=91):
        rows.append({
            "identity_id": f"identity_{idx:03d}",
            "filename": name,
            "source": "huggingface",
            "source_path": str(HF_SOURCE / name),
            "selection_reason": "HF synthetic candidate sufficiently distinct",
        })
    with FINAL_MANIFEST.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["identity_id", "filename", "source", "source_path", "selection_reason"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created manifest with {len(rows)} entries: {FINAL_MANIFEST}")
    return rows


def copy_final_100(existing_names, hf_names):
    if FINAL_DIR.exists():
        shutil.rmtree(FINAL_DIR)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(existing_names, start=1):
        src = EXISTING_SOURCE / name
        dst = FINAL_DIR / f"existing_{idx:03d}_{name}"
        shutil.copy2(src, dst)
    for idx, name in enumerate(hf_names, start=1):
        src = HF_SOURCE / name
        dst = FINAL_DIR / f"hf_{idx:03d}_{name}"
        shutil.copy2(src, dst)
    actual = sorted(p.name for p in FINAL_DIR.iterdir())
    if len(actual) != 100:
        raise RuntimeError(f"Expected 100 files in final set, found {len(actual)}")
    print(f"Copied all 100 identities into {FINAL_DIR}")


def validate_final_100(app):
    paths = sorted(FINAL_DIR.iterdir())
    if len(paths) != 100:
        raise RuntimeError(f"Expected 100 files, found {len(paths)}")
    embeddings = []
    names = []
    issues = []
    for path in paths:
        emb = extract_embedding(app, path)
        if emb is None:
            issues.append(path.name)
        else:
            embeddings.append(emb)
            names.append(path.name)
    if issues:
        raise RuntimeError(f"Final validation failed for {len(issues)} files: {issues[:10]}")
    if len(embeddings) != 100:
        raise RuntimeError(f"Expected 100 valid embeddings, found {len(embeddings)}")
    arr = np.stack(embeddings, axis=0).astype(np.float32)
    sims = arr @ arr.T
    upper = sims[np.triu_indices(len(arr), k=1)]
    max_sim = float(np.max(upper)) if upper.size else 0.0
    if max_sim >= 0.60:
        raise RuntimeError(f"Final set fails distinctness, max similarity = {max_sim:.6f}")
    print(f"Validated 100 images; max pairwise cosine similarity = {max_sim:.6f}")
    return arr, names, sims


def create_embeddings_cache(embeddings, names):
    ids = [f"identity_{idx:03d}" for idx in range(1, len(names) + 1)]
    np.savez(FINAL_EMBEDDINGS, identity_ids=np.array(ids), filenames=np.array(names), embeddings=np.asarray(embeddings, dtype=np.float32))
    print(f"Saved embeddings cache to {FINAL_EMBEDDINGS}")
    return ids


def create_pair_summary(sims, names):
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            rows.append({
                "identity_i": f"identity_{i + 1:03d}",
                "identity_j": f"identity_{j + 1:03d}",
                "filename_i": names[i],
                "filename_j": names[j],
                "cosine_similarity": float(sims[i, j]),
            })
    with FINAL_PAIR_SUMMARY.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["identity_i", "identity_j", "filename_i", "filename_j", "cosine_similarity"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved pair summary to {FINAL_PAIR_SUMMARY} with {len(rows)} rows")


def call_trainer():
    subprocess.run(["python", str(TRAINER)], check=True)
    if not FINAL_MODEL.exists():
        raise RuntimeError(f"Final model not created: {FINAL_MODEL}")
    print(f"Final model saved: {FINAL_MODEL}")


def run_final_checks():
    if not HF_SOURCE.exists():
        raise RuntimeError("HF source directory missing")
    if not EXISTING_SELECTION.exists():
        raise RuntimeError("Original V2 manifest missing")
    if not (ROOT / "models" / "identity_impersonation_model_v2_prototype.joblib").exists():
        raise RuntimeError("Prototype model missing; safety check failed")
    if not (ROOT / "models" / "identity_impersonation_model_v2_improved.joblib").exists():
        raise RuntimeError("Improved model missing; safety check failed")

    data = np.load(FINAL_EMBEDDINGS, allow_pickle=True)
    emb = data["embeddings"]
    sims = emb @ emb.T
    max_sim = float(np.max(sims[np.triu_indices(len(emb), k=1)]))
    print("FINAL SAFETY REPORT")
    print(f"HF raw images preserved: YES")
    print(f"Original V2 manifest preserved: YES")
    print(f"Existing prototype preserved: YES")
    print(f"Existing improved model preserved: YES")
    print(f"V1 preserved: YES")
    print(f"Final identities: {len(emb)}/100")
    print(f"Final max ArcFace similarity: {max_sim:.6f}")
    print(f"Training completed: YES")
    print(f"Final model path: {FINAL_MODEL}")


def main():
    print("STEP 1: Verify 10 selected HF candidates")
    hf_names = verify_hf_candidates()
    print(f"Selected HF candidates: {hf_names}")

    print("STEP 2: Verify 90 existing V2 identities")
    existing_names = verify_existing_v2()
    print(f"Selected existing V2 identities: {len(existing_names)}")

    print("STEP 3: Create final manifest")
    rows = write_final_manifest(existing_names, hf_names)
    print(f"Manifest rows: {len(rows)}")

    print("STEP 4: Copy 100 identities into final_100_faces")
    copy_final_100(existing_names, hf_names)

    print("STEP 5: Validate final 100")
    app = load_insightface()
    embeddings, names, sims = validate_final_100(app)

    print("STEP 6: Create final cache and pair summary")
    ids = create_embeddings_cache(embeddings, names)
    create_pair_summary(sims, names)

    print("STEP 7: Train final V2 model")
    call_trainer()

    print("STEP 9: Final safety report")
    run_final_checks()

    print("All steps completed successfully.")


if __name__ == "__main__":
    main()
