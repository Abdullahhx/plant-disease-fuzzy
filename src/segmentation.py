"""Infected-area estimation with OpenCV colour segmentation.

Idea (simple enough to explain in the viva):
  1. Find the LEAF: PlantVillage backgrounds are grey/white, so the leaf is the
     big colourful (saturated) object. Keep the largest blob, fill its holes
     (dark dead spots inside the leaf are still leaf).
  2. Find HEALTHY tissue: leaf pixels whose hue is green.
  3. INFECTED = leaf pixels that are not healthy green (brown, yellow, black).
  4. infected_pct = infected pixels / leaf pixels * 100.

All images here are RGB uint8 arrays (what PIL gives). OpenCV works in BGR
internally, so we convert where needed. Every threshold lives in config.py.

Try it on sample images:  python -m src.segmentation   (saves results/segmentation_samples.png)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import config


def load_image_rgb(path, size: int = config.IMG_SIZE) -> np.ndarray:
    """Read an image file as an RGB uint8 array resized to size x size."""
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _kernel(size: int = config.MORPH_KERNEL_SIZE) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def background_colour_ab(rgb: np.ndarray) -> np.ndarray:
    """Estimate the background colour (Lab a,b) from the image border.

    Only low-saturation border pixels are used (the leaf often touches the
    border). If there are too few, assume a neutral grey background.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    w = config.BORDER_WIDTH
    border = np.zeros(rgb.shape[:2], dtype=bool)
    border[:w], border[-w:], border[:, :w], border[:, -w:] = True, True, True, True
    candidates = border & (hsv[..., 1] < config.BG_SAT_MAX)
    if candidates.sum() < 0.2 * border.sum():
        return np.array([128.0, 128.0])            # neutral grey in OpenCV Lab
    return np.median(lab[candidates][:, 1:], axis=0).astype(np.float32)


def leaf_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of leaf pixels (True = leaf).

    A pixel is leaf if its COLOUR (Lab a,b) is clearly different from the
    background colour. Brightness (L) is ignored, so a shadow, which is just a
    darker version of the background, is not counted as leaf. Strongly
    saturated pixels (e.g. dead brown tissue) also count as leaf. Blue/purple
    hues never occur on these leaves, so they are excluded too.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, v = hsv[..., 0], hsv[..., 2]
    dist = np.linalg.norm(lab[..., 1:] - background_colour_ab(rgb), axis=-1)
    not_blue_purple = (h < config.LEAF_HUE_EXCLUDE[0]) | (h > config.LEAF_HUE_EXCLUDE[1])
    s = hsv[..., 1]
    colourful = (dist >= config.LEAF_AB_DIST_MIN) | (s >= config.LEAF_SAT_STRONG)
    mask = (colourful & not_blue_purple & (v >= config.LEAF_VAL_MIN)).astype(np.uint8)

    # Clean up: open removes specks, close joins small gaps.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel())
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel())

    # Keep only the largest connected blob (the leaf).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:                       # nothing found
        return np.zeros(mask.shape, dtype=bool)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = (labels == largest).astype(np.uint8)

    # Fill holes: dark/grey dead spots inside the leaf outline are still leaf.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def healthy_mask(rgb: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    """Boolean mask of healthy green pixels inside the leaf."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s = hsv[..., 0], hsv[..., 1]
    green = ((h >= config.HEALTHY_HUE_MIN) & (h <= config.HEALTHY_HUE_MAX)
             & (s >= config.HEALTHY_SAT_MIN))
    return green & leaf


def infected_mask(rgb: np.ndarray, leaf: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask of infected pixels = leaf AND NOT healthy green (small specks removed)."""
    if leaf is None:
        leaf = leaf_mask(rgb)
    infected = (leaf & ~healthy_mask(rgb, leaf)).astype(np.uint8)
    infected = cv2.morphologyEx(infected, cv2.MORPH_OPEN, _kernel(3))
    return infected.astype(bool)


def make_overlay(rgb: np.ndarray, leaf: np.ndarray, infected: np.ndarray) -> np.ndarray:
    """Copy of the image with infected pixels tinted red and the leaf outlined in yellow."""
    out = rgb.copy()
    red = np.array(config.OVERLAY_COLOR_BGR[::-1], dtype=np.float32)   # config is BGR
    a = config.OVERLAY_ALPHA
    out[infected] = ((1 - a) * out[infected] + a * red).astype(np.uint8)
    contours, _ = cv2.findContours(leaf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 215, 0), 1)
    return out


def analyse(image) -> dict:
    """Full segmentation for one image (file path or RGB array).

    Returns:
        infected_pct  float 0..100 (0 if no leaf was found)
        leaf_pct      share of the image covered by the leaf (sanity check)
        leaf_mask, infected_mask   boolean arrays
        overlay       RGB uint8 image for the UI / report
    """
    rgb = load_image_rgb(image) if isinstance(image, (str, Path)) else np.asarray(image, dtype=np.uint8)
    if rgb.shape[:2] != (config.IMG_SIZE, config.IMG_SIZE):
        rgb = cv2.resize(rgb, (config.IMG_SIZE, config.IMG_SIZE), interpolation=cv2.INTER_AREA)
    leaf = leaf_mask(rgb)
    infected = infected_mask(rgb, leaf)
    leaf_pixels = int(leaf.sum())
    pct = 100.0 * infected.sum() / leaf_pixels if leaf_pixels else 0.0
    return {
        "infected_pct": round(float(pct), 2),
        "leaf_pct": round(100.0 * leaf_pixels / leaf.size, 2),
        "leaf_mask": leaf,
        "infected_mask": infected,
        "overlay": make_overlay(rgb, leaf, infected),
    }


# ---------------------------------------------------------------------------
# Visual check: grid of original / leaf mask / overlay for sample images
# ---------------------------------------------------------------------------
def sample_grid(classes: list[str] | None = None, per_class: int = 1,
                out_path: Path = config.RESULTS_DIR / "segmentation_samples.png",
                split: str = "val"):
    """Save a grid for visual tuning. Uses the VALIDATION split (never test)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.read_csv(config.SPLITS_DIR / f"{split}.csv")
    if classes:
        df = df[df.label.isin(classes)]
    rows = df.groupby("label").sample(per_class, random_state=config.SEED)
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.5, 2.5 * len(rows)))
    axes = np.atleast_2d(axes)
    for ax_row, (_, r) in zip(axes, rows.iterrows()):
        rgb = load_image_rgb(config.RAW_DIR / r.filepath)
        res = analyse(rgb)
        ax_row[0].imshow(rgb)
        ax_row[0].set_title(config.display_name(r.label), fontsize=7)
        ax_row[1].imshow(res["leaf_mask"], cmap="gray")
        ax_row[1].set_title(f"leaf mask ({res['leaf_pct']:.0f}% of image)", fontsize=7)
        ax_row[2].imshow(res["overlay"])
        ax_row[2].set_title(f"infected {res['infected_pct']:.1f}%", fontsize=7)
        for ax in ax_row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    import sys
    print("Saved", sample_grid(sys.argv[1:] or None))
