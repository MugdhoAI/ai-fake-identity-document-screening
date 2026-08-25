# Project plan

## Objective
Deliver a local, explainable screening MVP for synthetic identity documents. It is a research prototype—not a government-verification service.

## Implementation sequence
1. Build the FastAPI service, static dashboard, secure upload, and health check.
2. Add non-destructive preprocessing, OCR adapter, validation rules, and image-forensics signals.
3. Add configurable risk scoring, stored results, and explainable visual overlays.
4. Provide synthetic-data generation, training/evaluation baselines, tests, Docker, and documentation.

## Design decisions
- FastAPI and vanilla HTML/CSS/JS keep deployment simple.
- OCR and model dependencies are adapters: unavailable models never block the demonstration flow.
- Demo mode labels deterministic heuristic outputs clearly; it never represents them as trained-model predictions.
- Files remain local, use randomized identifiers, and can be removed with the retention script.
