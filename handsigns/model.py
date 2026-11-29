"""Compact CNN for static 64×64 RGB images, normalised to [0, 1]."""

import tensorflow as tf


def build_model(classes: int):
    if classes < 2:
        raise ValueError("at least two classes required")
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input((64, 64, 3)),
            tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPool2D(),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPool2D(),
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPool2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(classes),
        ]
    )
