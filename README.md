# Hand-sign Recognition

An educational CNN baseline for classifying **static hand images**. Train on
labelled folders, evaluate a separate test partition, and predict one image
with the same preprocessing and saved label order.

## Results and scope

A small real ASL-MNIST run achieved **259/480 correct (53.96%)**, macro F1 0.5285,
after eight CPU epochs on 960 training images. The balanced majority baseline is
20/480 (4.17%). [Experiment and raw results](results/asl-mnist-small/README.md)
include class metrics, predictions, exact splits, and a checkpoint manifest.
Signer IDs are unavailable; related captures may cross partitions. These results
do not establish performance on new signers, camera footage, or full sign language.

The original `model/saved_model.pb` lacks its variable checkpoint and cannot load.
Its labels and accuracy remain unverified; see the [artifact audit](docs/legacy-model.md).
The new pipeline trains a complete replacement `.keras` model.

## Setup and example

Use Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --group dev
uv run pytest
uv run python -m handsigns.prepare_mnist
uv run python -m handsigns.train --data data/asl-mnist-small \
  --out outputs/asl-mnist-small-v1 --epochs 8 --batch-size 32 --seed 7
uv run python -m handsigns.predict \
  --checkpoint outputs/asl-mnist-small-v1/classifier.keras \
  --image examples/asl-mnist-A.jpg
```

The downloader obtains a pinned public subset without API keys. It records
source IDs and hashes; the run configuration is in `configs/asl-mnist-small.json`.
Training reports learning curves, per-class precision/recall/F1, a confusion
matrix, and every test prediction. Output directories cannot be overwritten.

## Use the trained baseline

The [v1 checkpoint release](https://github.com/mohamedAtoui/Hand-sign-recognition/releases/tag/asl-mnist-small-v1)
contains the measured model. Download, verify, and predict without training:

```bash
mkdir -p outputs/pretrained
curl -fL https://github.com/mohamedAtoui/Hand-sign-recognition/releases/download/asl-mnist-small-v1/asl-mnist-small-v1-checkpoint.tar.gz -o outputs/pretrained/checkpoint.tar.gz
echo '8f1a7985695b75b7aa41588465b57d0657a4919409d84aca1b5866e82c8eb0b5  outputs/pretrained/checkpoint.tar.gz' | shasum -a 256 -c -
tar -xzf outputs/pretrained/checkpoint.tar.gz -C outputs/pretrained
uv run python -m handsigns.predict \
  --checkpoint outputs/pretrained/classifier.keras --image examples/asl-mnist-A.jpg
```

## Use your own data

Create explicit partitions with matching class folders:

```text
data/signs/
  train/A/*.jpg        train/B/*.jpg
  validation/A/*.jpg   validation/B/*.jpg
  test/A/*.jpg         test/B/*.jpg
```

Folder names become labels, sorted alphabetically and saved with the model.
Keep people and recording sessions separate across partitions. The loader rejects
identical file content across splits; it cannot identify related frames or signers.
See [dataset notes](docs/dataset.md) for provenance and evaluation limits.

```bash
uv run python -m handsigns.train \
  --data data/signs --out outputs/custom --epochs 10 --seed 7
```

Images are EXIF-oriented, converted to RGB, resized to 64×64 with bilinear
interpolation, and scaled to `[0, 1]`. Training streams bounded batches.
Probabilities are uncalibrated model scores. Inspect errors before enlarging the
network or reporting performance on a different image source.

## Layout

- `handsigns/` — preprocessing, CNN, dataset preparation, training, and inference.
- `configs/`, `results/`, `examples/` — frozen experiment and measured outputs.
- `tests/`, `docs/` — checks, dataset guidance, and the legacy-model audit.
- `model/` — original incomplete graph, retained for provenance.
