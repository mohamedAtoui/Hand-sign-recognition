import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import tensorflow as tf

from handsigns.data import manifest, preprocess
from handsigns.model import build_model
from handsigns.predict import predict


def test_shared_preprocessing_has_expected_shape_and_range(tmp_path):
    path = tmp_path / "gray.png"
    Image.new("L", (20, 30), 255).save(path)
    image = preprocess(path)
    assert image.shape == (64, 64, 3)
    assert image.dtype == np.float32
    assert np.all(image == 1)


def test_manifest_labels_and_cross_split_duplicate_rejection(tmp_path):
    for split_index, split in enumerate(("train", "validation", "test")):
        for class_index, label in enumerate(("B", "A")):
            folder = tmp_path / split / label
            folder.mkdir(parents=True)
            Image.new("RGB", (4, 4), (10 + split_index, 20 + class_index, 30)).save(
                folder / "image.png"
            )
    labels, partitions = manifest(tmp_path)
    assert labels == ["A", "B"]
    assert len(partitions["test"]) == 2
    (tmp_path / "test/A/image.png").write_bytes(
        (tmp_path / "train/A/image.png").read_bytes()
    )
    with pytest.raises(ValueError, match="duplicate"):
        manifest(tmp_path)


def test_clean_model_save_reload_and_prediction(tmp_path):
    tf.keras.utils.set_random_seed(1)
    model = build_model(2)
    image = tmp_path / "image.png"
    Image.new("RGB", (12, 16), (120, 80, 30)).save(image)
    expected = tf.nn.softmax(model(preprocess(image)[None], training=False)).numpy()[0]
    checkpoint = tmp_path / "classifier.keras"
    model.save(checkpoint)
    (tmp_path / "metadata.json").write_text(
        json.dumps(
            {
                "labels": ["A", "B"],
                "checkpoint_sha256": hashlib.sha256(
                    checkpoint.read_bytes()
                ).hexdigest(),
            }
        )
    )
    result = predict(checkpoint, image)
    np.testing.assert_allclose(
        list(result["probabilities"].values()), expected, atol=1e-6
    )
    assert result["label"] in ["A", "B"]
