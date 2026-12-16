"""Evaluation: metrics, confusion matrix, training curves, confidence analysis.

All functions save their output into a results folder so the report can use
the figures and tables directly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

import config


def predict_dataset(model, ds):
    """Run the model over a (non-shuffled) dataset. Returns (y_true, y_prob)."""
    y_true, y_prob = [], []
    for images, labels in ds:
        y_prob.append(model.predict_on_batch(images))
        y_true.append(np.argmax(labels.numpy(), axis=1))
    return np.concatenate(y_true), np.concatenate(y_prob)


def compute_metrics(y_true, y_prob) -> dict:
    """Accuracy + macro and weighted precision / recall / F1."""
    y_pred = y_prob.argmax(axis=1)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": p, "recall_macro": r, "f1_macro": f,
        "precision_weighted": pw, "recall_weighted": rw, "f1_weighted": fw,
    }


def save_classification_report(y_true, y_prob, classes, path: Path):
    """Per-class precision / recall / F1 / support as CSV."""
    report = classification_report(
        y_true, y_prob.argmax(axis=1), labels=range(len(classes)),
        target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(path)


def plot_confusion_matrix(y_true, y_prob, classes, path: Path, title: str):
    """Row-normalised confusion matrix (each row sums to 1 = recall per class)."""
    cm = confusion_matrix(y_true, y_prob.argmax(axis=1), labels=range(len(classes)))
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    names = [config.display_name(c) for c in classes]
    size = max(8, len(classes) * 0.45)
    fig, ax = plt.subplots(figsize=(size + 2, size))
    sns.heatmap(cm_norm, cmap="Greens", vmin=0, vmax=1, square=True,
                xticklabels=names, yticklabels=names, cbar_kws={"label": "fraction of true class"},
                annot=len(classes) <= 12, fmt=".2f", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(Path(path).with_suffix(".csv"))


def plot_history(histories: dict[str, pd.DataFrame], path: Path):
    """Training vs validation accuracy and loss for each training run.

    histories: {"run name": DataFrame with columns accuracy, val_accuracy, loss, val_loss}
    Runs are drawn one after another on the x axis (phase 1 then phase 2).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, h in histories.items():
        start = 1
        if name.startswith("MobileNetV2 fine-tune") and "MobileNetV2 frozen" in histories:
            start = len(histories["MobileNetV2 frozen"]) + 1
        epochs = np.arange(start, start + len(h))
        for ax, metric in zip(axes, ("accuracy", "loss")):
            line, = ax.plot(epochs, h[metric], label=f"{name} train")
            ax.plot(epochs, h[f"val_{metric}"], "--", color=line.get_color(), label=f"{name} val")
    for ax, metric in zip(axes, ("Accuracy", "Loss")):
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.set_title(f"Training vs validation {metric.lower()}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def confidence_analysis(y_true, y_prob, out_dir: Path, split_name: str = "val") -> pd.DataFrame:
    """Help choose UNSURE_CONFIDENCE.

    For several thresholds: what fraction of predictions would be flagged
    "Unsure", and how accurate the remaining predictions are.
    Saves a table + histogram of top confidence for correct vs wrong predictions.
    """
    conf = y_prob.max(axis=1)
    correct = y_prob.argmax(axis=1) == y_true
    rows = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        kept = conf >= t
        rows.append({
            "threshold": t,
            "flagged_unsure_pct": 100 * (~kept).mean(),
            "wrong_caught_pct": 100 * ((~kept) & ~correct).sum() / max(1, (~correct).sum()),
            "accuracy_on_kept": correct[kept].mean() if kept.any() else float("nan"),
        })
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"confidence_thresholds_{split_name}.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 41)
    ax.hist(conf[correct], bins=bins, alpha=0.7, label=f"correct ({correct.sum()})", color="#4a7c59")
    ax.hist(conf[~correct], bins=bins, alpha=0.8, label=f"wrong ({(~correct).sum()})", color="#c0392b")
    ax.set_yscale("log")
    ax.set_xlabel("Top-class confidence")
    ax.set_ylabel("Images (log scale)")
    ax.set_title(f"Confidence of correct vs wrong predictions ({split_name})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"confidence_hist_{split_name}.png", dpi=130)
    plt.close(fig)
    return table
