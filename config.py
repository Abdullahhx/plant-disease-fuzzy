"""Central configuration: every tunable value for the project lives here.

Other modules import from this file instead of hard-coding numbers, so the
team can change a threshold or path in one place and explain it in the report.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "PlantVillage"      # one sub-folder per class
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"                 # train.csv / val.csv / test.csv
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

MODEL_PATH = MODELS_DIR / "mobilenetv2_tomato.keras"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_cnn_tomato.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
CROP = "Tomato"  # fallback: "Potato" (3 classes) if time runs short

# Folder names as they appear in PlantVillage. Verify against the downloaded
# copy: some mirrors spell them slightly differently.
CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]
HEALTHY_CLASS = "Tomato___healthy"
NUM_CLASSES = len(CLASS_NAMES)

TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# ---------------------------------------------------------------------------
# Image / training
# ---------------------------------------------------------------------------
IMG_SIZE = 224
BATCH_SIZE = 32

# Augmentation (training set only)
AUG_ROTATION_DEG = 20
AUG_ZOOM = 0.15
AUG_BRIGHTNESS = 0.2

# MobileNetV2 two-phase training
DROPOUT = 0.3
PHASE1_EPOCHS = 5            # frozen base, train head only
PHASE1_LR = 1e-3
PHASE2_EPOCHS = 5            # fine-tune top layers
PHASE2_LR = 1e-5
FINE_TUNE_LAST_N_LAYERS = 30
EARLY_STOP_PATIENCE = 3

# Baseline CNN (trained from scratch)
BASELINE_EPOCHS = 8
BASELINE_LR = 1e-3

# ---------------------------------------------------------------------------
# Segmentation (OpenCV HSV, H in 0..179, S and V in 0..255)
# Starting values: tune on sample images in notebook 03 and log changes in
# results/decisions.md.
# ---------------------------------------------------------------------------
LEAF_SAT_MIN = 40            # background is low-saturation (grey/white)
LEAF_VAL_MIN = 30            # ignore very dark background / shadows
HEALTHY_HUE_MIN = 35
HEALTHY_HUE_MAX = 85
HEALTHY_SAT_MIN = 40
MORPH_KERNEL_SIZE = 5
OVERLAY_COLOR_BGR = (0, 0, 255)   # red highlight for infected pixels
OVERLAY_ALPHA = 0.5

# ---------------------------------------------------------------------------
# Fuzzy system (scikit-fuzzy)
# trap = trapezoid (a, b, c, d), tri = triangle (a, b, c)
# ---------------------------------------------------------------------------
AREA_UNIVERSE = (0, 100, 0.5)        # start, stop, step  (percent)
CONF_UNIVERSE = (0, 1, 0.01)
SEVERITY_UNIVERSE = (0, 10, 0.1)

AREA_MF = {
    "Low": ("trap", [0, 0, 10, 25]),
    "Medium": ("tri", [15, 40, 65]),
    "High": ("trap", [50, 75, 100, 100]),
}
CONF_MF = {
    "Low": ("trap", [0, 0, 0.5, 0.7]),
    "Medium": ("tri", [0.55, 0.75, 0.9]),
    "High": ("trap", [0.8, 0.9, 1, 1]),
}
SEVERITY_MF = {
    "Mild": ("trap", [0, 0, 2, 4]),
    "Moderate": ("tri", [3, 5, 7]),
    "Severe": ("trap", [6, 8, 10, 10]),
}

# Each rule: (area set, confidence set or None, severity set, flag text or None)
FUZZY_RULES = [
    ("Low", None, "Mild", None),
    ("Medium", None, "Moderate", None),
    ("High", None, "Severe", None),
    ("Low", "Low", "Moderate", None),
    ("Medium", "Low", "Moderate", "Low confidence: recheck with another photo."),
    ("High", "High", "Severe", None),
]

# Healthy prediction at or above this confidence skips fuzzy grading
HEALTHY_SKIP_CONFIDENCE = 0.80

# Hard-threshold rule used only for the fuzzy-vs-crisp comparison in the report
CRISP_THRESHOLDS = {"Mild": (0, 20), "Moderate": (20, 50), "Severe": (50, 100)}

ADVICE = {
    "None": "No disease detected. Keep monitoring the plant.",
    "Mild": "Monitor the plant, remove the few affected leaves, improve airflow.",
    "Moderate": "Remove affected leaves, avoid overhead watering, consider a "
                "suitable fungicide or treatment for the detected disease.",
    "Severe": "Isolate or remove heavily infected plants, apply treatment "
              "promptly, consult a local agriculture expert.",
}
DISCLAIMER = "Educational project, not professional agronomy advice."

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
API_PORT = 8000
FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
MAX_UPLOAD_MB = 5
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}
