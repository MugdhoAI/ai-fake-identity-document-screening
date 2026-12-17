import csv
import json

import pytest

from evaluation.harness import (
    Record,
    SplitOverlapError,
    assert_no_source_overlap,
    build_report,
    evaluate_records,
    load_dataset,
    resolve_splits,
    write_reports,
)


def _record(source_id, label=1, category="text", score=None, split=None):
    return Record(source_id=source_id, label=label, category=category, score=score, split=split)


def test_overlap_check_passes_for_disjoint_sources():
    assert_no_source_overlap(
        {"train": [_record("a"), _record("b")], "test": [_record("c")]}
    )


def test_overlap_check_fails_loudly():
    with pytest.raises(SplitOverlapError) as error:
        assert_no_source_overlap(
            {"train": [_record("a"), _record("b")], "test": [_record("b"), _record("c")]}
        )
    assert "b" in str(error.value)
    assert "train" in str(error.value)
    assert "test" in str(error.value)


def test_resolve_splits_fails_on_overlap():
    records = [
        _record("a", split="train"),
        _record("a", split="test"),
    ]
    with pytest.raises(SplitOverlapError):
        resolve_splits(records)


def test_resolve_splits_defaults_to_test():
    splits = resolve_splits([_record("a"), _record("b")])
    assert list(splits) == ["test"]
    assert len(splits["test"]) == 2


def test_variants_of_one_source_stay_together():
    records = [
        _record("doc1", category="none"),
        _record("doc1", category="text"),
        _record("doc2", category="photo"),
    ]
    splits = resolve_splits(records)
    source_ids = {row.source_id for row in splits["test"]}
    assert source_ids == {"doc1", "doc2"}


def test_evaluate_records_separates_seen_and_unseen():
    records = [
        _record("a", label=1, category="text", score=0.9),
        _record("b", label=0, category="none", score=0.1),
        _record("c", label=1, category="face_swap", score=0.7),
        _record("d", label=0, category="recompression", score=0.6),
    ]
    result = evaluate_records(records, seen_categories=["text", "none"], threshold=0.5)
    assert result["seen_categories"] == ["none", "text"]
    assert result["unseen_categories"] == ["face_swap", "recompression"]
    assert result["seen"]["items"] == 2
    assert result["unseen"]["items"] == 2
    assert result["seen"]["metrics"]["accuracy"] == 1.0
    # face_swap is a true positive, recompression a false positive
    assert result["unseen"]["metrics"]["confusion_matrix"] == {"tn": 0, "fp": 1, "fn": 0, "tp": 1}


def test_evaluate_records_without_scores_measures_nothing():
    result = evaluate_records([_record("a", score=None), _record("b", score=None)])
    assert result["overall"]["metrics"] is None
    assert result["overall"]["items"] == 2
    assert result["overall"]["scored_items"] == 0


def test_load_dataset_csv(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("source_id,label,category,score\ns1,real,none,0.1\ns2,fake,text,0.9\n")
    dataset = load_dataset(path)
    assert [record.label for record in dataset.records] == [0, 1]
    assert dataset.records[1].category == "text"
    assert len(dataset.sha256) == 64


def test_load_dataset_json(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps({"items": [{"source_id": "s1", "label": 0, "category": "none"}]}))
    dataset = load_dataset(path)
    assert dataset.records[0].source_id == "s1"


def test_load_dataset_requires_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("source_id,label\ns1,1\n")
    with pytest.raises(ValueError, match="category"):
        load_dataset(path)


def test_load_dataset_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv")


def test_write_reports_contains_command_hash_and_metrics(tmp_path):
    data = tmp_path / "data.csv"
    data.write_text("source_id,label,category,score\ns1,0,none,0.1\ns2,1,text,0.9\n")
    dataset = load_dataset(data)
    report = build_report(
        "identity",
        dataset,
        "python -m evaluation.evaluate_identity --data data.csv",
        seen_categories=["none", "text"],
        threshold=0.5,
    )
    json_path, csv_path = write_reports(report, tmp_path / "reports")

    written = json.loads(json_path.read_text())
    assert written["command"] == "python -m evaluation.evaluate_identity --data data.csv"
    assert written["data"]["sha256"] == dataset.sha256
    assert written["data"]["path"] == str(data)
    assert written["subsets"]["overall"]["metrics"]["accuracy"] == 1.0

    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    overall = next(row for row in rows if row["subset"] == "overall")
    assert float(overall["f1"]) == pytest.approx(1.0)
