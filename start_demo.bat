@echo off
echo Starting Sentinel AI Document & Identity Screening
call .venv\Scripts\activate
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
