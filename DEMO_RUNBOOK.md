# Sentinel AI - Demo Runbook

## Overview
This runbook covers how to launch the demo server and walk stakeholders through the full AI-Based Fake Identity & Document Screening capabilities (Identity Verification V2, Deepfake Analysis, Document Forensics).

## Quick Start (Local Server)
```bash
# 1. Activate the environment
.venv\Scripts\activate

# 2. Start the FastAPI Uvicorn Server
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Navigate to `http://127.0.0.1:8000` to see the investigator dashboard.

## Running the Automated CLI Demo
To run the automated test of 8 synthetic scenarios that generates CSV and JSON audit reports:
```bash
python scripts/run_identity_v2_demo.py
```
Outputs are written to:
- `reports/identity_v2_demo_results.json`
- `reports/identity_v2_demo_results.csv`

## UI Demonstration Scenarios
Once the UI is running, click the demo buttons or upload files manually to demonstrate the capabilities. 

### Scenario 1: The Genuine Identity
- **Inputs**: Legitimate document and matching live selfie.
- **Expected Outcome**: `LOW RISK` (if document checks pass) or `MEDIUM/HIGH` if the synthetic document triggers the Deepfake detector or OCR warnings.
- **Key Detail to Highlight**: Point to the **Identity verification** tab showing `MATCH` and the high Cosine Similarity.

### Scenario 2: Impersonation / Identity Theft
- **Inputs**: Document belonging to Identity A, Selfie belonging to Identity B.
- **Expected Outcome**: `HIGH RISK` / `IMPERSONATION`. 
- **Key Detail to Highlight**: Highlight the low Cosine Similarity and how the 512-D ArcFace embedding accurately flags the non-matching face.

### Scenario 3: Document Tampering
- **Inputs**: Document image with digital splicing or text changes.
- **Expected Outcome**: `HIGH RISK` / `TAMPERED`.
- **Key Detail to Highlight**: Show the investigator the **Compression heatmap** under the Forensic Evidence section and point out the `TAMPERED` status in the Document Integrity card.

### Scenario 4: Deepfake / Synthetic Identity
- **Inputs**: AI-generated face or heavily manipulated portrait.
- **Expected Outcome**: `HIGH RISK` / `SUSPICIOUS` deepfake.
- **Key Detail to Highlight**: Show the new **Deepfake Analysis** column on the dashboard highlighting a high *Manipulation probability* based on the ViT model.
