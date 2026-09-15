"""Propose a cleaner V2 identity selection without changing project inputs."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAIR_REPORT = ROOT / "reports" / "identity_v2_all_pair_similarities.csv"
PROPOSED_REPORT = ROOT / "reports" / "identity_v2_clean_selection_proposed.csv"
SUMMARY_REPORT = ROOT / "reports" / "identity_v2_conflict_summary.csv"
THRESHOLD = 0.60
MANUAL_IDENTITIES = {
    "collage_image_1_01.png",
    "collage_image_1_02.png",
    "collage_image_1_03.png",
}


def load_pairs() -> tuple[list[str], list[tuple[str, str, float]]]:
    with PAIR_REPORT.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = sorted({row["identity_a"] for row in rows} | {row["identity_b"] for row in rows})
    pairs = [
        (row["identity_a"], row["identity_b"], float(row["cosine_similarity"]))
        for row in rows
        if float(row["cosine_similarity"]) >= THRESHOLD
    ]
    pairs.sort(key=lambda pair: (-pair[2], pair[0], pair[1]))
    return names, pairs


def conflict_stats(
    identities: set[str], pairs: list[tuple[str, str, float]]
) -> tuple[dict[str, int], dict[str, float]]:
    counts = defaultdict(int)
    maximums = defaultdict(float)
    for identity_a, identity_b, similarity in pairs:
        if identity_a in identities and identity_b in identities:
            counts[identity_a] += 1
            counts[identity_b] += 1
            maximums[identity_a] = max(maximums[identity_a], similarity)
            maximums[identity_b] = max(maximums[identity_b], similarity)
    return dict(counts), dict(maximums)


def build_proposal(
    names: list[str], conflict_pairs: list[tuple[str, str, float]]
) -> tuple[set[str], list[str], dict[str, int], dict[str, float]]:
    remaining = set(names)
    removed: list[str] = []
    while True:
        counts, maximums = conflict_stats(remaining, conflict_pairs)
        if not counts:
            return remaining, removed, counts, maximums
        identity = max(counts, key=lambda name: (counts[name], maximums[name], name))
        remaining.remove(identity)
        removed.append(identity)


def write_reports(
    names: list[str], conflict_pairs: list[tuple[str, str, float]],
    proposed: set[str], removed: list[str]
) -> None:
    original_counts, original_maximums = conflict_stats(set(names), conflict_pairs)
    with PROPOSED_REPORT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "filename", "original_selected", "proposed_selected", "reason",
            "max_similarity", "conflict_count",
        ])
        for name in names:
            if name in proposed:
                reason = "preserved; no remaining conflict at threshold"
            else:
                reason = "removed by conflict-resolution priority"
            writer.writerow([
                name,
                "TRUE",
                str(name in proposed).upper(),
                reason,
                f"{original_maximums.get(name, 0.0):.6f}",
                original_counts.get(name, 0),
            ])

    summary_rows = [
        ("threshold", THRESHOLD),
        ("original_identities", len(names)),
        ("conflicting_identities", len(original_counts)),
        ("conflicting_pairs", len(conflict_pairs)),
        ("proposed_clean_identities", len(proposed)),
        ("identities_removed", len(removed)),
    ]
    with SUMMARY_REPORT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        writer.writerows(summary_rows)


def main() -> None:
    if not PAIR_REPORT.is_file():
        raise FileNotFoundError(f"All-pair report not found: {PAIR_REPORT}")
    names, conflict_pairs = load_pairs()
    proposed, removed, _, _ = build_proposal(names, conflict_pairs)
    write_reports(names, conflict_pairs, proposed, removed)
    conflicting_names = sorted({name for pair in conflict_pairs for name in pair[:2]})

    print("IDENTITY V2 CLEAN SELECTION PROPOSAL")
    print(f"Threshold: cosine similarity >= {THRESHOLD:.2f}")
    print(f"Original identities: {len(names)}")
    print(f"Conflicting identities: {len(conflicting_names)}")
    print(f"Conflicting pairs: {len(conflict_pairs)}")
    print(f"Proposed clean identities: {len(proposed)}")
    print(f"Identities removed: {len(removed)}")
    print()
    print("Conflict pairs (highest to lowest):")
    for identity_a, identity_b, similarity in conflict_pairs:
        print(f"  {identity_a} <-> {identity_b}: {similarity:.6f}")
    print()
    print("Proposed removal list:")
    for name in removed:
        print(f"  {name}")
    print()
    print("Manual-test identities:")
    for name in sorted(MANUAL_IDENTITIES):
        status = "REMOVED BY PROPOSAL" if name in removed else "PRESERVED BY PROPOSAL"
        print(f"  {name}: {status}")
    print()
    print(f"Proposed report: {PROPOSED_REPORT}")
    print(f"Conflict summary: {SUMMARY_REPORT}")


if __name__ == "__main__":
    main()