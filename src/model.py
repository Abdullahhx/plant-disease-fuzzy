"""Model builders: MobileNetV2 transfer learning model and a small baseline CNN.

Both models take raw RGB images (float32, 0..255, 224x224) as input and do
augmentation + scaling INSIDE the model:
  * augmentation layers are only active during training (Keras switches them
    off automatically for predict/evaluate);
  * scaling is a Rescaling layer, so the saved .keras file contains everything
    and the app does not need to remember any preprocessing step.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, Model

import config


def augmentation_block() -> tf.keras.Sequential:
    """Random flips, rotation (+-20 deg), zoom and brightness (training only)."""
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(config.AUG_ROTATION_DEG / 360.0),   # fraction of a full turn
        layers.RandomZoom(config.AUG_ZOOM),
        layers.RandomBrightness(config.AUG_BRIGHTNESS, value_range=(0, 255)),
    ], name="augmentation")


def build_mobilenetv2(num_classes: int, weights: str | None = "imagenet"):
    """MobileNetV2 (ImageNet weights, frozen) + new classification head.

    Returns (model, base) so train.py can unfreeze the top of `base` in phase 2.

    Head: GlobalAveragePooling2D -> Dropout(0.3) -> Dense(num_classes, softmax)
    """
    size = config.IMG_SIZE
    inputs = layers.Input(shape=(size, size, 3), name="image")
    x = augmentation_block()(inputs)
    # MobileNetV2 expects pixels in [-1, 1]:  x / 127.5 - 1
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")(x)

    base = tf.keras.applications.MobileNetV2(
        weights=weights, include_top=False, input_shape=(size, size, 3))
    base.trainable = False
    # training=False keeps BatchNorm layers in inference mode, also while
    # fine-tuning (recommended in the Keras transfer learning guide).
    x = base(x, training=False)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(config.DROPOUT, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return Model(inputs, outputs, name="mobilenetv2_plantvillage"), base


def unfreeze_top_layers(base: Model, n_layers: int = config.FINE_TUNE_LAST_N_LAYERS):
    """Phase 2: make the last `n_layers` of the base trainable (BatchNorm stays frozen)."""
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def build_baseline_cnn(num_classes: int) -> Model:
    """Small CNN trained from scratch (3 conv blocks), for comparison with transfer learning."""
    size = config.IMG_SIZE
    inputs = layers.Input(shape=(size, size, 3), name="image")
    x = augmentation_block()(inputs)
    x = layers.Rescaling(1.0 / 255, name="scale_0_1")(x)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(config.DROPOUT)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return Model(inputs, outputs, name="baseline_cnn")
