"""API tests (need the trained model in models/; skipped otherwise)."""
import io

import numpy as np
import pytest
from PIL import Image

import config

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="trained model not present")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from backend.main import app
    with TestClient(app) as c:   # "with" runs the lifespan (model load)
        yield c


def _png(rgb) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _leaf_image():
    """Synthetic green ellipse with a brown patch on grey background."""
    import cv2
    img = np.full((224, 224, 3), 200, np.uint8)
    cv2.ellipse(img, (112, 112), (90, 55), 0, 0, 360, (60, 140, 50), -1)
    cv2.circle(img, (90, 110), 25, (120, 80, 40), -1)
    return img


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] and r.json()["num_classes"] == 38


def test_fuzzy_config(client):
    r = client.get("/fuzzy/config")
    assert r.status_code == 200 and len(r.json()["rules"]) == 6


def test_predict_contract(client):
    r = client.post("/predict", files={"file": ("leaf.png", _png(_leaf_image()), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["severity_label"] in {"None", "Mild", "Moderate", "Severe", "Unsure"}
    assert len(body["top3"]) == 3
    assert body["overlay_png_base64"].startswith("data:image/png;base64,")
    if body["severity_label"] == "Unsure":
        assert body["severity_score"] is None and body["fuzzy"] is None and body["note"]


def test_predict_real_image(client):
    import pandas as pd
    row = pd.read_csv(config.SPLITS_DIR / "test.csv").query("label == 'Tomato___Early_blight'").iloc[0]
    data = (config.RAW_DIR / row.filepath).read_bytes()
    r = client.post("/predict", files={"file": ("leaf.jpg", data, "image/jpeg")})
    body = r.json()
    assert body["disease"] == "Tomato___Early_blight"
    assert body["severity_label"] in {"Mild", "Moderate", "Severe"}
    assert body["fuzzy"]["rules_fired"]


def test_blank_image_is_unsure(client):
    # A plain grey picture: softmax still picks a class, but no leaf is found -> Unsure.
    grey = np.full((224, 224, 3), 128, np.uint8)
    body = client.post("/predict", files={"file": ("grey.png", _png(grey), "image/png")}).json()
    assert body["severity_label"] == "Unsure"
    assert body["severity_score"] is None and body["fuzzy"] is None and body["infected_pct"] is None
    assert body["note"] == config.NO_LEAF_NOTE


def test_rejects_wrong_type(client):
    r = client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_rejects_corrupt_image(client):
    r = client.post("/predict", files={"file": ("a.jpg", b"not really a jpeg", "image/jpeg")})
    assert r.status_code == 400


def test_rejects_too_large(client):
    big = b"\xff" * (config.MAX_UPLOAD_MB * 1024 * 1024 + 10)
    r = client.post("/predict", files={"file": ("big.jpg", big, "image/jpeg")})
    assert r.status_code == 400
