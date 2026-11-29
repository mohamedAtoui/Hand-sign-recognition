"""Train, reload, and evaluate a static image classifier on explicit splits."""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import tensorflow as tf

from handsigns.data import IMAGE_SIZE, dataset, manifest, preprocess
from handsigns.model import build_model


def run(data: Path, out: Path, epochs=10, batch_size=32, seed=7):
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    labels, partitions = manifest(data)
    train_data = dataset(data, partitions["train"], batch_size, shuffle=True, seed=seed)
    validation_data = dataset(data, partitions["validation"], batch_size)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    model = build_model(len(labels))
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=epochs,
        verbose=2,
        shuffle=False,
    )
    out.mkdir(parents=True)
    checkpoint = out / "classifier.keras"
    model.save(checkpoint)
    reloaded = tf.keras.models.load_model(checkpoint)
    example = preprocess(data / partitions["train"][0]["path"])[None]
    expected = model(example, training=False).numpy()
    np.testing.assert_allclose(
        expected, reloaded(example, training=False).numpy(), atol=1e-6
    )
    test_y = np.array([row["label_index"] for row in partitions["test"]])
    probabilities = np.concatenate(
        [
            tf.nn.softmax(reloaded(images, training=False)).numpy()
            for images, _ in dataset(data, partitions["test"], batch_size)
        ]
    )
    predictions = probabilities.argmax(axis=1)
    confusion = tf.math.confusion_matrix(
        test_y, predictions, num_classes=len(labels)
    ).numpy()
    per_class = {}
    for index, label in enumerate(labels):
        true_positive = int(confusion[index, index])
        support = int(confusion[index].sum())
        predicted_count = int(confusion[:, index].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support
        per_class[label] = {
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0,
        }
    report = {
        "schema_version": 1,
        "task": "static_image_classification",
        "labels": labels,
        "preprocessing": {
            "size": IMAGE_SIZE,
            "channels": "RGB",
            "range": [0, 1],
            "resize": "Pillow bilinear",
            "exif_transpose": True,
        },
        "config": {"epochs": epochs, "batch_size": batch_size, "seed": seed},
        "environment": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "source_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
        },
        "manifest": partitions,
        "dataset_source": (
            json.loads((data / "source.json").read_text())
            if (data / "source.json").exists()
            else None
        ),
        "history": {
            key: [float(value) for value in values]
            for key, values in history.history.items()
        },
        "test_count": len(test_y),
        "correct": int((predictions == test_y).sum()),
        "test_accuracy": float((predictions == test_y).mean()),
        "majority_baseline_accuracy": float(np.bincount(test_y).max() / len(test_y)),
        "macro_f1": float(np.mean([row["f1"] for row in per_class.values()])),
        "class_metrics": per_class,
        "confusion_matrix": confusion.tolist(),
        "class_recall": {
            label: float(confusion[i, i] / confusion[i].sum())
            for i, label in enumerate(labels)
        },
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "predictions": [
            {
                "path": row["path"],
                "expected": labels[int(truth)],
                "predicted": labels[int(predicted)],
                "probabilities": probability.tolist(),
            }
            for row, truth, predicted, probability in zip(
                partitions["test"], test_y, predictions, probabilities
            )
        ],
    }
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "labels": labels,
                "preprocessing": report["preprocessing"],
                "checkpoint_sha256": report["checkpoint_sha256"],
            },
            indent=2,
        )
        + "\n"
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(out / "report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    run(args.data, args.out, args.epochs, args.batch_size, args.seed)


if __name__ == "__main__":
    main()
