"""Explicit dataset partitions and one shared RGB image preprocessing path."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

IMAGE_SIZE = 64
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) / 255.0


def manifest(root: Path) -> tuple[list[str], dict]:
    train = root / "train"
    labels = sorted(path.name for path in train.iterdir() if path.is_dir())
    if len(labels) < 2:
        raise ValueError("training needs at least two class directories")
    seen = {}
    partitions = {}
    for split in ("train", "validation", "test"):
        directory = root / split
        classes = sorted(path.name for path in directory.iterdir() if path.is_dir())
        if classes != labels:
            raise ValueError(f"{split} class directories must match train: {labels}")
        records = []
        for label in labels:
            files = sorted(
                p
                for p in (directory / label).rglob("*")
                if p.is_file() and p.suffix.lower() in EXTENSIONS
            )
            if not files:
                raise ValueError(f"{split}/{label} contains no supported images")
            for path in files:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in seen and seen[digest] != (split, label):
                    raise ValueError(f"duplicate image content across splits: {path}")
                seen[digest] = (split, label)
                records.append(
                    {
                        "path": str(path.relative_to(root)),
                        "label": label,
                        "label_index": labels.index(label),
                        "sha256": digest,
                    }
                )
        partitions[split] = records
    return labels, partitions


def dataset(root: Path, records: list[dict], batch_size: int, shuffle=False, seed=7):
    def images():
        for row in records:
            yield preprocess(root / row["path"]), np.int64(row["label_index"])

    data = tf.data.Dataset.from_generator(
        images,
        output_signature=(
            tf.TensorSpec((IMAGE_SIZE, IMAGE_SIZE, 3), tf.float32),
            tf.TensorSpec((), tf.int64),
        ),
    ).apply(tf.data.experimental.assert_cardinality(len(records)))
    if shuffle:
        data = data.shuffle(min(1024, len(records)), seed=seed)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return data.batch(batch_size).with_options(options).prefetch(1)
