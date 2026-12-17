# Evaluation harness

Reproducible evaluation for the identity/tampering and deepfake models. It runs
without a private dataset or GPU and depends only on the Python standard library.

## Commands

```bash
python -m evaluation.evaluate_identity --help
python -m evaluation.evaluate_deepfake --help
```

## Input

A CSV or JSON dataset with one row per item:

| Column | Required | Meaning |
|---|---|---|
| `source_id` | yes | document or subject id; the split is made on it |
| `label` | yes | `0`/`1`, or `genuine`/`manipulated`, `real`/`fake` |
| `category` | yes | manipulation category, for example `text`, `face_swap` |
| `score` | no | model score in `[0, 1]` for the manipulated class |
| `path` | no | image path, recorded for reference |
| `split` | no | `train`/`validation`/`test`; without it all sources go to `test` |

## Output

`--out` (default `reports/`) receives `<model>_evaluation.json` and
`<model>_evaluation.csv`. The JSON holds the exact command, the dataset path and
SHA-256, the split summary and the metric values for the overall, seen and
unseen subsets and for each category.

## Guarantees

- The split is per `source_id` and an overlap raises an error instead of
  silently leaking a document or subject across splits.
- No metric is invented. Without scores the report says metrics are not
  measured; ROC AUC is `null` when only one class is present.
- Metrics come from `evaluation/metrics.py`, which is unit-tested against
  hand-computed values in `tests/test_metrics.py`.
