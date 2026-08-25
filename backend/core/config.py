from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
UPLOADS = ROOT / "uploads"
RESULTS = ROOT / "results"
FRONTEND = ROOT / "frontend"
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
DEMO_MODE = os.getenv("DEMO_MODE", "true").lower() == "true"
DEEPFAKE_MODEL_ID = os.getenv("DEEPFAKE_MODEL_ID", "dima806/deepfake_vs_real_image_detection")
HF_HOME = os.getenv("HF_HOME", str(ROOT / ".hf-cache"))
for directory in (UPLOADS, RESULTS):
    directory.mkdir(parents=True, exist_ok=True)
