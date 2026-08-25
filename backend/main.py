from __future__ import annotations
import json
import shutil
import uuid
from pathlib import Path
import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from backend.core.config import FRONTEND, MAX_UPLOAD_BYTES, RESULTS, UPLOADS
from backend.schemas.results import AnalysisResponse
from backend.services.preprocessing import preprocess
from backend.services.ocr_service import extract_fields
from backend.services.validation import validate
from backend.services.forensics import analyze_face, analyze_tampering
from backend.services.risk import score

app = FastAPI(title="AI-Based Fake Identity & Document Screening", version="0.1.0", description="Research/hackathon prototype. Results are screening cues, never an authenticity determination.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

@app.get("/", include_in_schema=False)
def dashboard(): return FileResponse(FRONTEND / "index.html")

@app.get("/api/health")
def health(): return {"status": "ok", "mode": "DEMO", "message": "Service is running. Demo results are not trained-model predictions."}

async def save_image(file: UploadFile) -> Path:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "Upload a PNG, JPEG, or WebP image.")
    payload = await file.read()
    if not payload or len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image must be between 1 byte and {MAX_UPLOAD_BYTES // 1024 // 1024} MB.")
    image_id = uuid.uuid4().hex
    suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[file.content_type]
    destination = UPLOADS / f"{image_id}{suffix}"
    destination.write_bytes(payload)
    if cv2.imread(str(destination)) is None:
        destination.unlink(missing_ok=True)
        raise HTTPException(422, "The uploaded file is not a readable image.")
    return destination

def public_file(path: Path) -> str: return f"/api/files/{path.name}"

@app.get("/api/files/{filename}", include_in_schema=False)
def files(filename: str):
    path = RESULTS / Path(filename).name
    if not path.is_file(): raise HTTPException(404, "Result image not found.")
    return FileResponse(path)

@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze(document: UploadFile = File(...), selfie: UploadFile | None = File(None)):
    original_path = await save_image(document)
    image_id = uuid.uuid4().hex
    image = cv2.imread(str(original_path))
    processed = preprocess(image)
    processed_path = RESULTS / f"{image_id}_processed.jpg"
    cv2.imwrite(str(processed_path), processed)
    ocr = extract_fields(str(processed_path))
    validation = validate(ocr)
    tampering, overlay = analyze_tampering(processed)
    heatmap_path = RESULTS / f"{image_id}_heatmap.jpg"
    cv2.imwrite(str(heatmap_path), overlay)
    deepfake = analyze_face(processed)
    face_match = None
    if selfie:
        selfie_path = await save_image(selfie)
        selfie_img = cv2.imread(str(selfie_path))
        selfie_face = analyze_face(selfie_img)
        face_match = {"status": "NOT AVAILABLE", "note": "Face-verification model is optional and not installed.", "selfie_face_count": selfie_face["face_count"]}
    risk_score, level, reasons = score(validation, tampering, deepfake)
    result = AnalysisResponse(id=image_id, mode="DEMO", screening_risk=level, risk_score=risk_score, reasons=reasons, ocr=ocr, validation=validation, tampering=tampering, deepfake=deepfake, face_match=face_match, images={"original": public_file(original_path) if original_path.parent == RESULTS else f"/api/upload/{original_path.name}", "processed": public_file(processed_path), "heatmap": public_file(heatmap_path)}, disclaimer="Research/hackathon prototype. This assessment is not government verification or a legal determination of document authenticity.")
    (RESULTS / f"{image_id}.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result

@app.get("/api/upload/{filename}", include_in_schema=False)
def upload_file(filename: str):
    path = UPLOADS / Path(filename).name
    if not path.is_file(): raise HTTPException(404, "Upload not found.")
    return FileResponse(path)

@app.post("/api/ocr")
async def ocr(document: UploadFile = File(...)):
    return extract_fields(str(await save_image(document)))

@app.post("/api/tampering")
async def tampering(document: UploadFile = File(...)):
    path = await save_image(document); data, _ = analyze_tampering(cv2.imread(str(path))); return data

@app.post("/api/deepfake")
async def deepfake(document: UploadFile = File(...)):
    path = await save_image(document); return analyze_face(cv2.imread(str(path)))

@app.post("/api/face-match")
async def face_match(document: UploadFile = File(...), selfie: UploadFile = File(...)):
    return {"status": "NOT AVAILABLE", "note": "Install an independent ArcFace/InsightFace adapter to enable face matching."}

@app.get("/api/result/{result_id}", response_model=AnalysisResponse)
def get_result(result_id: str):
    path = RESULTS / f"{Path(result_id).name}.json"
    if not path.is_file(): raise HTTPException(404, "Analysis result not found.")
    return json.loads(path.read_text(encoding="utf-8"))

@app.post("/api/train/evaluate")
def evaluate():
    return {"status": "baseline only", "message": "Run scripts/evaluate.py after generating data and training model weights. No metrics are fabricated by this API."}
