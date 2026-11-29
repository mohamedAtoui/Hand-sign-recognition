# Hand-sign Recognition

An educational CNN baseline for classifying **static hand images**. Train on
labelled folders, evaluate on a separate test partition, and predict one image
with the same preprocessing and saved label order.

## Status

The original TensorFlow graph is incomplete: `model/saved_model.pb` has no
variable checkpoint, and TensorFlow cannot load it. Its labels, preprocessing,
and accuracy are unverified. [Artifact audit](docs/legacy-model.md) records the
actual load failure. The new pipeline trains its own complete `.keras` model.

No trained replacement or real held-out accuracy is published. Tests use small
synthetic images to verify code, not recognition quality. This is not a complete
sign-language recogniser; static classification does not model motion or grammar.

## Setup

Use Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --group dev
uv run pytest
```

## Prepare images

Create explicit partitions with matching class folders:

```text
data/signs/
  train/A/*.jpg        train/B/*.jpg
  validation/A/*.jpg   validation/B/*.jpg
  test/A/*.jpg         test/B/*.jpg
```

Folder names become labels, sorted alphabetically and saved with the model.
Keep people and recording sessions separate across partitions. The loader rejects
identical file content across splits; it cannot detect related frames or signers.
See [dataset notes](docs/dataset.md) for the original dataset link and limitations.

## Train and predict

```bash
uv run python -m handsigns.train \
  --data data/signs --out outputs/baseline --epochs 10 --seed 7
uv run python -m handsigns.predict \
  --checkpoint outputs/baseline/classifier.keras --image example.jpg
```

Images are EXIF-oriented, converted to RGB, resized to 64×64 with bilinear
interpolation, and scaled to `[0, 1]`. Training streams images in bounded batches.
The report saves image hashes, split membership, label order, learning curves,
per-class recall, confusion matrix, and per-image test predictions. Output
directories cannot be overwritten accidentally.

Predicted probabilities are model scores; they are not calibrated guarantees.
For a useful experiment, inspect errors by signer and background before trying
a larger network. Collect or obtain a suitable dataset before reporting accuracy.

## Layout

- `handsigns/` — shared preprocessing, CNN, training, and inference.
- `tests/` — preprocessing, partition checks, and model save/reload tests.
- `docs/` — dataset guidance and the incomplete legacy-model audit.
- `model/` — original graph retained for provenance; not used by the new pipeline.
