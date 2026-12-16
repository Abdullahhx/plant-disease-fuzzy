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
# Kaggle "abdallahalidev/plantvillage-dataset", its "color" folder:
# one sub-folder per class (38 folders, 54,305 images).
RAW_DIR = DATA_DIR / "raw" / "PlantLeafDisease" / "color"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"                 # train.csv / val.csv / test.csv
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

OUTSIDE_DIR = DATA_DIR / "outside"              # small non-PlantVillage sanity set

MODEL_PATH = MODELS_DIR / "mobilenetv2_plantvillage.keras"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_cnn_plantvillage.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# Which crops to use. None = all 38 PlantVillage classes (14 crops).
# Fallback if training is too slow: CROP_FILTER = ["Tomato"]  (10 classes).
CROP_FILTER = None

# Class names are NOT hard-coded: they are read from the class folders in
# RAW_DIR (sorted alphabetically) by src/data_utils.py and saved to
# CLASS_NAMES_PATH, so training and inference always use the same order.
# Folder naming in PlantVillage: "Crop___Condition", e.g. "Apple___Apple_scab".
CLASS_SEPARATOR = "___"
HEALTHY_SUFFIX = "healthy"   # any class ending in this is a healthy class


def is_healthy(class_name: str) -> bool:
    """True if the class name is one of the healthy classes (any crop)."""
    return class_name.lower().endswith(HEALTHY_SUFFIX)


def display_name(class_name: str) -> str:
    """Turn 'Corn_(maize)___Common_rust_' into 'Corn (maize) - Common rust'."""
    crop, _, condition = class_name.partition(CLASS_SEPARATOR)
    clean = lambda s: " ".join(s.replace("_", " ").replace(",", " ").split())
    return f"{clean(crop)} - {clean(condition)}" if condition else clean(crop)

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
USE_CLASS_WEIGHTS = True     # classes range from ~150 to ~5,500 images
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
BORDER_WIDTH = 6             # px of image border used to estimate background colour
BG_SAT_MAX = 60              # border pixels below this saturation count as background
LEAF_AB_DIST_MIN = 14        # Lab colour distance from background to count as leaf
LEAF_SAT_STRONG = 75         # ...or saturation at least this (dead brown tissue)
LEAF_HUE_EXCLUDE = (100, 165)  # blue/purple hues = background or shadow, never leaf
LEAF_VAL_MIN = 30            # ignore pure black pixels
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

# Below this top-class confidence the prediction is treated as "Unsure"
# (probably an unsupported plant or a bad photo): no fuzzy grading.
# Tune on the validation set + outside sanity set.
UNSURE_CONFIDENCE = 0.60
UNSURE_NOTE = ("Not confident: this plant may not be one of the 14 supported "
               "crops. Try a clearer photo of a single leaf on a plain background.")

# Second "Unsure" check: segmentation must find a leaf covering at least this % of the image.
# The softmax classifier always picks one of 38 classes, even for a grey or white picture
# (it said "Corn healthy 99.9%" for a plain grey image). Chosen on validation images:
# 3% flags < 1% of real leaves (see results/decisions.md).
MIN_LEAF_PCT = 3.0
NO_LEAF_NOTE = ("No leaf was found in this image. Upload a photo of a single leaf "
                "that fills most of the picture, on a plain background.")

# Healthy prediction at or above this confidence skips fuzzy grading
HEALTHY_SKIP_CONFIDENCE = 0.80

# Hard-threshold rule used only for the fuzzy-vs-crisp comparison in the report
CRISP_THRESHOLDS = {"Mild": (0, 20), "Moderate": (20, 50), "Severe": (50, 100)}

ADVICE = {
    "None": "No disease detected. Keep monitoring the plant.",
    "Unsure": "Upload a clear photo of a single leaf from a supported crop.",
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
