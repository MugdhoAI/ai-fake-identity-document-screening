"""Evaluate the identity / document-tampering model.

Usage:
    python -m evaluation.evaluate_identity --data path/to/identity.csv --out reports/

The dataset needs columns ``source_id``, ``label`` and ``category``; ``score``,
``path`` and ``split`` are optional. The split is made by ``source_id`` and its
overlap is asserted. Metrics are written to JSON and CSV under ``--out``.
"""
from __future__ import annotations

from evaluation.harness import run

DESCRIPTION = (
    "Evaluate the identity / document-tampering model on a labelled dataset. "
    "The split is made by source_id so a document and its variants never cross it."
)


def main(argv: list[str] | None = None) -> int:
    return run("identity", DESCRIPTION, argv)


if __name__ == "__main__":
    raise SystemExit(main())
