"""Sanity tests for src/segmentation.py using synthetic "leaves".

Run:  python -m pytest tests -q
"""
import cv2
import numpy as np

from src.segmentation import analyse

GREY_BG = (150, 150, 155)          # RGB, plain PlantVillage-like background
GREEN = (60, 140, 50)              # healthy leaf colour
BROWN = (120, 75, 30)              # dead / diseased tissue


def _leaf_image(fill=GREEN, spot=None, spot_fraction=0.0):
    """Grey 224x224 image with an elliptical leaf; optionally the left part is `spot` coloured."""
    img = np.full((224, 224, 3), GREY_BG, dtype=np.uint8)
    leaf = np.zeros((224, 224), dtype=np.uint8)
    cv2.ellipse(leaf, (112, 112), (80, 55), 0, 0, 360, 1, -1)
    img[leaf == 1] = fill
    if spot is not None and spot_fraction > 0:
        xs = np.where(leaf.any(axis=0))[0]
        cut = xs.min() + int(spot_fraction * (xs.max() - xs.min()))
        region = (leaf == 1) & (np.arange(224)[None, :] < cut)
        img[region] = spot
    return img


def test_healthy_green_leaf_is_about_zero():
    res = analyse(_leaf_image(GREEN))
    assert res["infected_pct"] < 2


def test_fully_brown_leaf_is_high():
    res = analyse(_leaf_image(BROWN))
    assert res["infected_pct"] > 90


def test_half_brown_leaf_is_about_half():
    res = analyse(_leaf_image(GREEN, spot=BROWN, spot_fraction=0.5))
    assert 35 < res["infected_pct"] < 65


def test_leaf_is_found_and_background_ignored():
    res = analyse(_leaf_image(GREEN))
    true_leaf_pct = 100 * np.pi * 80 * 55 / (224 * 224)       # ellipse area ~27.5%
    assert abs(res["leaf_pct"] - true_leaf_pct) < 3


def test_dark_shadow_is_not_leaf():
    img = _leaf_image(GREEN)
    shadow = np.zeros((224, 224), dtype=np.uint8)
    cv2.ellipse(shadow, (140, 135), (80, 55), 0, 0, 360, 1, -1)
    leaf_px = np.all(img == GREEN, axis=-1)
    img[(shadow == 1) & ~leaf_px] = (75, 75, 78)              # darker grey = shadow
    res = analyse(img)
    assert res["infected_pct"] < 2


def test_empty_background_gives_zero_not_crash():
    img = np.full((224, 224, 3), GREY_BG, dtype=np.uint8)
    res = analyse(img)
    assert res["infected_pct"] == 0.0
    assert res["overlay"].shape == (224, 224, 3)
