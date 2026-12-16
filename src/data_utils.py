"""Data utilities: find images, make the fixed train/val/test split, load batches.

Run once from the repo root to create the split:
    python -m src.data_utils

This writes:
    data/splits/train.csv, val.csv, test.csv   (columns: filepath, label)
    models/class_names.json                    (class order used by the model)
    results/class_counts.csv, results/class_counts.png

File paths in the CSVs are RELATIVE to config.RAW_DIR, so the same CSVs work
on Colab: just pass a different raw_dir to make_dataset().
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config


# ---------------------------------------------------------------------------
# 1. Finding images and classes
# ---------------------------------------------------------------------------
def list_classes(raw_dir: Path = config.RAW_DIR) -> list[str]:
    """Return class folder names, sorted alphabetically (this order = model output order).

    If config.CROP_FILTER is set (e.g. ["Tomato"]), only those crops are kept.
    """
    classes = sorted(p.name for p in Path(raw_dir).iterdir() if p.is_dir())
    if config.CROP_FILTER:
        classes = [c for c in classes
                   if c.split(config.CLASS_SEPARATOR)[0] in config.CROP_FILTER]
    if not classes:
        raise FileNotFoundError(f"No class folders found in {raw_dir}")
    return classes


def list_images(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame:
    """Return a table with one row per image: filepath (relative, '/'-separated) and label."""
    raw_dir = Path(raw_dir)
    rows = []
    for cls in list_classes(raw_dir):
        for f in sorted((raw_dir / cls).iterdir()):
            if f.suffix.lower() in config.IMAGE_EXTENSIONS:
                rows.append({"filepath": f"{cls}/{f.name}", "label": cls})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. The fixed split
# ---------------------------------------------------------------------------
def make_split(df: pd.DataFrame, seed: int = config.SEED):
    """Stratified 70/15/15 split. Stratified = every class keeps the same proportions."""
    train_df, temp_df = train_test_split(
        df, test_size=config.VAL_FRAC + config.TEST_FRAC,
        stratify=df["label"], random_state=seed)
    rel_test = config.TEST_FRAC / (config.VAL_FRAC + config.TEST_FRAC)
    val_df, test_df = train_test_split(
        temp_df, test_size=rel_test, stratify=temp_df["label"], random_state=seed)
    return (train_df.reset_index(drop=True),
            val_df.reset_index(drop=True),
            test_df.reset_index(drop=True))


def save_split(train_df, val_df, test_df, splits_dir: Path = config.SPLITS_DIR):
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        d.to_csv(splits_dir / f"{name}.csv", index=False)


def load_split(name: str, splits_dir: Path = config.SPLITS_DIR) -> pd.DataFrame:
    """Load 'train', 'val' or 'test' as a DataFrame."""
    return pd.read_csv(Path(splits_dir) / f"{name}.csv")


def save_class_names(classes: list[str], path: Path = config.CLASS_NAMES_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(classes, indent=2), encoding="utf-8")


def load_class_names(path: Path = config.CLASS_NAMES_PATH) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compute_class_weights(train_df: pd.DataFrame, classes: list[str]) -> dict[int, float]:
    """Weight = total / (num_classes * count). Rare classes get bigger weights,
    so the model is not lazy about small classes like Potato___healthy."""
    counts = train_df["label"].value_counts()
    total, k = len(train_df), len(classes)
    return {i: total / (k * counts[c]) for i, c in enumerate(classes)}


# ---------------------------------------------------------------------------
# 3. tf.data loaders (used by train.py / evaluate.py, also on Colab)
# ---------------------------------------------------------------------------
def make_dataset(split_df: pd.DataFrame, classes: list[str], raw_dir: Path = config.RAW_DIR,
                 training: bool = False, batch_size: int = config.BATCH_SIZE,
                 cache: bool = False):
    """Build a tf.data.Dataset of (image, one_hot_label).

    Images come out as float32 in 0..255, size IMG_SIZE x IMG_SIZE. The model
    itself applies augmentation (training only) and MobileNetV2 preprocessing,
    so at inference we feed the same kind of raw resized image.

    cache=True keeps the decoded, resized images in RAM as uint8 (~5.7 GB for
    the train split), so JPEG decoding happens only in the first epoch.
    Use it on Kaggle (30 GB RAM), not on a small laptop.
    """
    import tensorflow as tf

    index = {c: i for i, c in enumerate(classes)}
    paths = [str(Path(raw_dir) / p) for p in split_df["filepath"]]
    labels = [index[l] for l in split_df["label"]]

    def _load(path, label):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, (config.IMG_SIZE, config.IMG_SIZE))
        img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)
        return img, label

    def _to_model_input(img, label):
        return tf.cast(img, tf.float32), tf.one_hot(label, len(classes))

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(min(len(paths), 10000), seed=config.SEED,
                        reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).map(_to_model_input, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------------------
# 4. Script entry point
# ---------------------------------------------------------------------------
def main():
    print(f"Reading images from {config.RAW_DIR}")
    df = list_images()
    classes = list_classes()
    print(f"Found {len(df)} images in {len(classes)} classes")

    train_df, val_df, test_df = make_split(df)
    save_split(train_df, val_df, test_df)
    save_class_names(classes)
    print(f"Split: train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    # Class counts table + chart for the report
    config.RESULTS_DIR.mkdir(exist_ok=True)
    counts = pd.DataFrame({
        "class": classes,
        "total": [int((df.label == c).sum()) for c in classes],
        "train": [int((train_df.label == c).sum()) for c in classes],
        "val": [int((val_df.label == c).sum()) for c in classes],
        "test": [int((test_df.label == c).sum()) for c in classes],
    })
    counts.to_csv(config.RESULTS_DIR / "class_counts.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = counts.sort_values("total")
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.barh([config.display_name(x) for x in c["class"]], c["total"], color="#4a7c59")
    ax.set_xlabel("Number of images")
    ax.set_title(f"PlantVillage class sizes ({len(df)} images, {len(classes)} classes)")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "class_counts.png", dpi=120)
    print("Saved results/class_counts.csv and results/class_counts.png")

    # Sanity checks: no image in two splits, every class in every split
    sets = [set(d.filepath) for d in (train_df, val_df, test_df)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "overlap!"
    assert (counts[["train", "val", "test"]] > 0).all().all(), "a class is missing from a split"
    print("Checks passed: no overlap between splits, every class in every split")


if __name__ == "__main__":
    main()
