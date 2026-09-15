# Final Demo Runbook

## Startup

From the project directory, run:

```powershell
cd "c:\Users\dell\Desktop\AI Based fake identity & document screening"
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH='.'
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open:

```text
http://127.0.0.1:8000
```

## Demo sequence

### Demo 1 — Genuine document

- Upload a clean demo document, such as `datasets/demo/demo_real_01.png`.
- Optionally attach the same image as the reference face when the demo is using a matching identity sample.
- Expected result: identity verified or low-risk response with explainable reasoning.
- Presenter message: "The document passes front-end validation, and the system reports that the identity and document signals are consistent."

### Demo 2 — Impersonation

- Upload a document that indicates identity mismatch or a different comparison image.
- Expected result: identity mismatch, increased risk score, and explanation of the biometric divergence.
- Presenter message: "The face comparison does not align with the document reference, which raises the identity risk signal."

### Demo 3 — Document tampering

- Upload `datasets/demo/demo_text_tampered_01.png` or `datasets/demo/demo_photo_tampered_01.png`.
- Expected result: tampering alert, elevated risk, and evidence panel showing manipulated indicators.
- Presenter message: "The document shows evidence of tampering and the risk engine increases the screening score accordingly."

### Demo 4 — Combined high-risk case

- Use a synthetic dossier with multiple signals active, such as tampered document + mismatched identity or a high-risk specimen.
- Expected result: a combined high-risk summary with multiple reasons and clear evidence listing.
- Presenter message: "This system does not rely on one signal alone; a high-risk case emerges when multiple screening cues align."

## What to say

- "This is a screening aid for human review, not an absolute determination of fraud."
- "The system flags suspicious directionality, but final decisions remain with an investigator."
- "Identity verification, document integrity, and OCR consistency are evaluated together."
- "Signals are intended to prioritize review, not to declare guilt or certainty."

## Demo notes

- The live backend is the canonical source of the result.
- The dashboard is intentionally simple and investigator-friendly.
- Keep the explanation language in terms of suspicion, indicators, and review requirement rather than certainty.
