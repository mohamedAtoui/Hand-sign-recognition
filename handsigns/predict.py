"""Predict one static image using a saved classifier and its ordered labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from handsigns.data import preprocess


def predict(checkpoint: Path, image: Path):
    metadata = json.loads((checkpoint.parent / "metadata.json").read_text())
    if (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        != metadata["checkpoint_sha256"]
    ):
        raise ValueError("checkpoint hash does not match its metadata")
    model = tf.keras.models.load_model(checkpoint)
    probabilities = tf.nn.softmax(
        model(preprocess(image)[None], training=False)
    ).numpy()[0]
    labels = metadata["labels"]
    if len(probabilities) != len(labels):
        raise ValueError("model output dimension differs from labels")
    index = int(np.argmax(probabilities))
    return {
        "label": labels[index],
        "probability": float(probabilities[index]),
        "probabilities": dict(zip(labels, probabilities.astype(float).tolist())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(predict(args.checkpoint, args.image), indent=2))


if __name__ == "__main__":
    main()
