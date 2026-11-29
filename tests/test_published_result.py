"""Check the published measurement against its individual predictions and inputs."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
RESULT = ROOT / "results/asl-mnist-small"


def test_published_report_reconciles_predictions_and_class_counts():
    compressed = (RESULT / "report.json.gz").read_bytes()
    checkpoint = json.loads((RESULT / "checkpoint.json").read_text())
    assert hashlib.sha256(compressed).hexdigest() == checkpoint["report_sha256"]
    report = json.loads(gzip.decompress(compressed))
    labels = report["labels"]
    confusion = np.zeros((len(labels), len(labels)), dtype=int)
    for row in report["predictions"]:
        assert labels[int(np.argmax(row["probabilities"]))] == row["predicted"]
        confusion[labels.index(row["expected"]), labels.index(row["predicted"])] += 1
    np.testing.assert_array_equal(confusion, report["confusion_matrix"])
    assert int(confusion.trace()) == report["correct"]
    assert int(confusion.sum()) == report["test_count"]
    assert report["test_accuracy"] == confusion.trace() / confusion.sum()
    assert len(labels) == 24
    np.testing.assert_array_equal(confusion.sum(axis=1), np.full(24, 20))
    with (RESULT / "class-metrics.csv").open() as file:
        metrics = list(csv.DictReader(file))
    assert [row["label"] for row in metrics] == labels
    for index, row in enumerate(metrics):
        assert float(row["recall"]) == confusion[index, index] / 20
        assert int(row["support"]) == 20
    selection = report["dataset_source"]["selection"]
    assert len({row["source_sample_id"] for row in selection}) == len(selection)
    for row in selection:
        official_split = "test" if row["split"] == "test" else "train"
        assert Path(row["source_path"]).name.startswith(official_split + "_")
    example = json.loads((RESULT / "example.json").read_text())
    assert (
        hashlib.sha256((ROOT / example["image"]).read_bytes()).hexdigest()
        == example["source"]["sha256"]
    )
