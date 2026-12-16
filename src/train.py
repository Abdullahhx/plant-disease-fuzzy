"""Train the baseline CNN and MobileNetV2 (two phases), then evaluate on the test set.

Usage (from the repo root):
    python -m src.train --raw-dir <folder with 38 class folders> --out-dir <output folder>

On Kaggle:
    python -m src.train --raw-dir "/kaggle/input/.../color" --out-dir /kaggle/working --cache

Quick local smoke test (tiny subset, 1 epoch each, checks the code runs):
    python -m src.train --smoke

Outputs (inside --out-dir):
    models/mobilenetv2_plantvillage.keras      best fine-tuned model (used by the app)
    models/mobilenetv2_plantvillage.weights.h5 same weights (fallback if .keras won't load)
    models/baseline_cnn_plantvillage.keras
    models/class_names.json
    results/metrics_comparison.csv             baseline vs frozen vs fine-tuned (TEST set)
    results/classification_report_*.csv        per-class precision/recall/F1
    results/confusion_matrix_*.png/.csv
    results/training_curves.png, history_*.csv
    results/confidence_thresholds_val.csv      helps choose UNSURE_CONFIDENCE
    results/run_info.json

Rule followed: all decisions (early stopping, best checkpoint, thresholds) use the
VALIDATION set. The TEST set is only used at the very end to report numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src import data_utils, evaluate


def set_seeds(seed: int = config.SEED):
    import tensorflow as tf
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def fit(model, train_ds, val_ds, epochs, lr, class_weight, ckpt_path: Path, log_path: Path):
    """Compile and train with EarlyStopping (val_loss) and best-checkpoint saving."""
    import tensorflow as tf
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.EARLY_STOP_PATIENCE,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_loss",
                                           save_best_only=True, verbose=1),
        tf.keras.callbacks.CSVLogger(str(log_path)),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        class_weight=class_weight, callbacks=callbacks, verbose=2)
    return pd.DataFrame(history.history)


def evaluate_on_test(name, model, test_ds, classes, results_dir: Path) -> dict:
    """Final test-set numbers + per-class report + confusion matrix for one model."""
    slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    y_true, y_prob = evaluate.predict_dataset(model, test_ds)
    metrics = {"model": name, **evaluate.compute_metrics(y_true, y_prob)}
    evaluate.save_classification_report(y_true, y_prob, classes,
                                        results_dir / f"classification_report_{slug}.csv")
    evaluate.plot_confusion_matrix(y_true, y_prob, classes,
                                   results_dir / f"confusion_matrix_{slug}.png",
                                   title=f"{name}: test set (row-normalised)")
    print(f"[TEST] {name}: accuracy={metrics['accuracy']:.4f}  macro F1={metrics['f1_macro']:.4f}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=config.ROOT_DIR)
    ap.add_argument("--cache", action="store_true", help="cache decoded images in RAM (Kaggle)")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--baseline-epochs", type=int, default=config.BASELINE_EPOCHS)
    ap.add_argument("--phase1-epochs", type=int, default=config.PHASE1_EPOCHS)
    ap.add_argument("--phase2-epochs", type=int, default=config.PHASE2_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch each")
    args = ap.parse_args()

    import tensorflow as tf
    set_seeds()
    t0 = time.time()
    print("TensorFlow", tf.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))

    models_dir, results_dir = args.out_dir / "models", args.out_dir / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ---- data -------------------------------------------------------------
    classes = data_utils.load_class_names()
    train_df, val_df, test_df = (data_utils.load_split(s) for s in ("train", "val", "test"))
    missing = [p for p in pd.concat([train_df, val_df, test_df]).filepath
               if not (args.raw_dir / p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images from the split CSVs are missing in "
                                f"{args.raw_dir}, e.g. {missing[:3]}")
    if args.smoke:
        train_df, val_df, test_df = (d.sample(n=min(len(d), 96), random_state=config.SEED)
                                     for d in (train_df, val_df, test_df))
        args.baseline_epochs = args.phase1_epochs = args.phase2_epochs = 1
    print(f"Images: train={len(train_df)} val={len(val_df)} test={len(test_df)} | classes={len(classes)}")

    class_weight = (data_utils.compute_class_weights(train_df, classes)
                    if config.USE_CLASS_WEIGHTS and not args.smoke else None)
    mk = lambda df, training: data_utils.make_dataset(df, classes, args.raw_dir,
                                                      training=training, cache=args.cache,
                                                      batch_size=args.batch_size)
    train_ds, val_ds, test_ds = mk(train_df, True), mk(val_df, False), mk(test_df, False)

    from src.model import build_baseline_cnn, build_mobilenetv2, unfreeze_top_layers
    histories, test_metrics = {}, []
    (models_dir / "class_names.json").write_text(json.dumps(classes, indent=2))

    # ---- 1. baseline CNN --------------------------------------------------
    if not args.skip_baseline:
        print("\n=== Baseline CNN (from scratch) ===")
        baseline = build_baseline_cnn(len(classes))
        histories["Baseline CNN"] = fit(
            baseline, train_ds, val_ds, args.baseline_epochs, config.BASELINE_LR, class_weight,
            models_dir / "baseline_cnn_plantvillage.keras", results_dir / "history_baseline.csv")
        test_metrics.append(evaluate_on_test("Baseline CNN", baseline, test_ds, classes, results_dir))
        del baseline

    # ---- 2. MobileNetV2 phase 1: frozen base -----------------------------
    print("\n=== MobileNetV2 phase 1: frozen base, train head ===")
    model, base = build_mobilenetv2(len(classes))
    histories["MobileNetV2 frozen"] = fit(
        model, train_ds, val_ds, args.phase1_epochs, config.PHASE1_LR, class_weight,
        models_dir / "mobilenetv2_frozen.keras", results_dir / "history_phase1_frozen.csv")
    test_metrics.append(evaluate_on_test("MobileNetV2 (frozen)", model, test_ds, classes, results_dir))

    # ---- 3. MobileNetV2 phase 2: fine-tune top layers ---------------------
    print(f"\n=== MobileNetV2 phase 2: fine-tune last {config.FINE_TUNE_LAST_N_LAYERS} layers ===")
    unfreeze_top_layers(base)
    final_path = models_dir / "mobilenetv2_plantvillage.keras"
    histories["MobileNetV2 fine-tune"] = fit(
        model, train_ds, val_ds, args.phase2_epochs, config.PHASE2_LR, class_weight,
        final_path, results_dir / "history_phase2_finetune.csv")
    model.save(final_path)  # best weights restored by EarlyStopping
    model.save_weights(models_dir / "mobilenetv2_plantvillage.weights.h5")
    test_metrics.append(evaluate_on_test("MobileNetV2 (fine-tuned)", model, test_ds, classes, results_dir))

    # ---- 4. reports -------------------------------------------------------
    pd.DataFrame(test_metrics).round(4).to_csv(results_dir / "metrics_comparison.csv", index=False)
    evaluate.plot_history(histories, results_dir / "training_curves.png")

    # Validation set (not test!) is used to choose the "Unsure" threshold.
    y_true_val, y_prob_val = evaluate.predict_dataset(model, val_ds)
    table = evaluate.confidence_analysis(y_true_val, y_prob_val, results_dir, "val")

    info = {
        "tensorflow": tf.__version__,
        "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
        "minutes": round((time.time() - t0) / 60, 1),
        "num_classes": len(classes),
        "images": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "epochs_run": {k: len(v) for k, v in histories.items()},
        "smoke_test": args.smoke,
    }
    (results_dir / "run_info.json").write_text(json.dumps(info, indent=2))

    print("\n=== TEST SET RESULTS ===")
    print(pd.DataFrame(test_metrics).round(4).to_string(index=False))
    print("\n=== Unsure-threshold analysis (validation set) ===")
    print(table.round(4).to_string(index=False))
    print(f"\nDone in {info['minutes']} min. Outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
