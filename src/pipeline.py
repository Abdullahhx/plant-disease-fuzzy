"""End-to-end prediction: image -> disease, infected area, fuzzy severity, advice.

Order (see ARCHITECTURE.md §6):
  1. Classify with MobileNetV2.
  2. confidence < UNSURE_CONFIDENCE      -> "Unsure" (no severity, ask for a better photo).
     segmentation finds almost no leaf (< MIN_LEAF_PCT) -> "Unsure" too.
  3. healthy class and conf >= HEALTHY_SKIP_CONFIDENCE -> "None" (no fuzzy grading).
  4. Otherwise segment the infected area and grade it with the fuzzy system.

Usage:
    p = Predictor()               # loads the model once (a few seconds)
    result = p.predict(image_bytes_or_path)

    python -m src.pipeline path/to/leaf.jpg     # quick CLI check
"""
from __future__ import annotations

import os

# Must be set before TensorFlow is imported. On the dev laptop (i5-8265U, TF 2.22)
# oneDNN made one MobileNetV2 call take ~4.7 s; without it ~0.2 s. Accuracy is unchanged.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import config
from src import fuzzy_severity, segmentation


def load_rgb(image) -> np.ndarray:
    """Bytes, file path or PIL image -> RGB uint8 array, IMG_SIZE x IMG_SIZE.

    exif_transpose fixes phone photos that are stored sideways.
    Raises ValueError if the data is not a readable image.
    """
    try:
        if isinstance(image, (bytes, bytearray)):
            img = Image.open(io.BytesIO(image))
        elif isinstance(image, (str, Path)):
            img = Image.open(image)
        else:
            img = image
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:  # PIL raises several different error types
        raise ValueError("Could not read the image file.") from exc
    img = img.resize((config.IMG_SIZE, config.IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def to_png_data_url(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class Predictor:
    """Holds the loaded model so it is created only once (at API start-up)."""

    def __init__(self, model_path=config.MODEL_PATH, class_names_path=config.CLASS_NAMES_PATH):
        import tensorflow as tf  # imported here so the rest of the module loads fast

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Download it from the Kaggle output "
                "(plant_disease_outputs.zip) into models/.")
        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.class_names = json.loads(Path(class_names_path).read_text())
        n_out = self.model.output_shape[-1]
        if n_out != len(self.class_names):
            raise ValueError(f"Model has {n_out} outputs but class_names.json has "
                             f"{len(self.class_names)} classes.")

    def warm_up(self):
        """First call to a TF model is slow (graph build); do it at start-up."""
        self.classify(np.zeros((config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.uint8))

    def classify(self, rgb: np.ndarray) -> np.ndarray:
        # Rescaling to [-1, 1] is inside the model, so feed raw 0..255 values.
        # Calling the model directly is much faster than model.predict() for one image.
        x = rgb.astype(np.float32)[None, ...]
        return np.asarray(self.model(x, training=False))[0]

    def predict(self, image) -> dict:
        rgb = load_rgb(image)
        probs = self.classify(rgb)
        order = np.argsort(probs)[::-1]
        top = int(order[0])
        disease = self.class_names[top]
        conf = float(probs[top])

        result = {
            "disease": disease,
            "disease_display": config.display_name(disease),
            "confidence": round(conf, 4),
            "top3": [{"label": self.class_names[i],
                      "label_display": config.display_name(self.class_names[i]),
                      "prob": round(float(probs[i]), 4)} for i in order[:3]],
            "infected_pct": None,
            "severity_score": None,
            "severity_label": None,
            "advice": None,
            "note": None,
            "fuzzy": None,
            "overlay_png_base64": None,
            "disclaimer": config.DISCLAIMER,
        }

        # Step 2: the classifier is not sure -> do not grade severity at all.
        if conf < config.UNSURE_CONFIDENCE:
            result.update(severity_label="Unsure", advice=fuzzy_severity.advice("Unsure"),
                          note=config.UNSURE_NOTE, overlay_png_base64=to_png_data_url(rgb))
            return result

        seg = segmentation.analyse(rgb)

        # Step 2b: no leaf found -> the class prediction is meaningless (softmax always picks something).
        if seg["leaf_pct"] < config.MIN_LEAF_PCT:
            result.update(severity_label="Unsure", advice=fuzzy_severity.advice("Unsure"),
                          note=config.NO_LEAF_NOTE, overlay_png_base64=to_png_data_url(rgb))
            return result

        result["infected_pct"] = seg["infected_pct"]
        result["overlay_png_base64"] = to_png_data_url(seg["overlay"])

        # Step 3: confidently healthy -> no disease, no fuzzy grading.
        if config.is_healthy(disease) and conf >= config.HEALTHY_SKIP_CONFIDENCE:
            result.update(severity_score=0.0, severity_label="None",
                          advice=fuzzy_severity.advice("None"))
            return result

        # Step 4: fuzzy severity from infected area + confidence.
        g = fuzzy_severity.grade(seg["infected_pct"], conf)
        result.update(
            severity_score=g["severity_score"],
            severity_label=g["severity_label"],
            advice=fuzzy_severity.advice(g["severity_label"]),
            note=g["note"],
            fuzzy={
                "area_memberships": g["area_memberships"],
                "confidence_memberships": g["confidence_memberships"],
                "severity_memberships": g["severity_memberships"],
                "rules_fired": g["rules_fired"],
            },
        )
        if config.is_healthy(disease):
            result["note"] = ("Probably healthy, but the model is not fully sure, "
                              "so the leaf was graded anyway.")
        return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m src.pipeline IMAGE [IMAGE ...]")
    predictor = Predictor()
    for path in sys.argv[1:]:
        r = predictor.predict(path)
        r.pop("overlay_png_base64")
        print(path)
        print(json.dumps(r, indent=2))
