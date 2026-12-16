# Architecture

Detailed spec: [PROJECT_GUIDE.md](PROJECT_GUIDE.md) sections 5 and 7. This file is the quick technical map.

## 1. Data flow

```
Leaf image (jpg/png)
   │
   ▼
Preprocess (224x224, RGB)
   │
   ├──────────────────────────┐
   ▼                          ▼
MobileNetV2 classifier     OpenCV HSV segmentation
(src/model.py)             (src/segmentation.py)
   │                          │
disease, confidence, top3   infected_pct, overlay
   │                          │
   └────────────┬─────────────┘
                ▼
     Fuzzy inference (skfuzzy)
     (src/fuzzy_severity.py)
                │
   severity_score, severity_label, advice, rules fired
                ▼
     src/pipeline.py  predict(image) -> dict
                ▼
     backend/main.py  FastAPI  POST /predict
                ▼
     frontend/ React + Vite + Recharts
```

## 2. Modules

| File | Responsibility | Depends on |
|---|---|---|
| `config.py` | Paths, `is_healthy()`, `display_name()`, IMG_SIZE=224, SEED=42, HSV thresholds, fuzzy MF params, rules, advice, UNSURE/HEALTHY thresholds | – |
| `src/data_utils.py` | Read the 38 class folders (optional `CROP_FILTER`), save `class_names.json`, stratified 70/15/15 split (saved CSVs), class weights, tf.data loaders, augmentation (train only) | config |
| `src/model.py` | `build_mobilenetv2(num_classes)`, `build_baseline_cnn(num_classes)` | config |
| `src/train.py` | Two-phase training: frozen head (lr 1e-3) → unfreeze last ~30 layers (lr 1e-5). EarlyStopping + ModelCheckpoint | data_utils, model |
| `src/evaluate.py` | Accuracy, precision, recall, F1 (macro + per class), confusion matrix, curves → `results/` | – |
| `src/segmentation.py` | `leaf_mask`, `infected_mask`, `infected_percentage`, `make_overlay` | config |
| `src/fuzzy_severity.py` | Build skfuzzy control system once; `grade(infected_pct, confidence)` → score, label, memberships, rules fired; `advice(label)` | config |
| `src/pipeline.py` | `Predictor` class (loads model + fuzzy once) and `predict(image_path_or_array) -> dict`. Order: classify → if conf < UNSURE → "Unsure"; elif healthy → "None"; else segment + fuzzy | all src |
| `backend/main.py` | FastAPI app: lifespan load + warm-up, `/health`, `/predict`, `/fuzzy/config`, CORS, upload validation | pipeline |
| `backend/schemas.py` | Pydantic response models matching the API contract | – |
| `frontend/src/api.js` | `predict(file)`, `getFuzzyConfig()`, mock mode via `VITE_USE_MOCK` | – |
| `frontend/src/components/` | UploadBox, ResultCard, OverlayCompare, SeverityGauge, FuzzyPanel, AdviceBanner | api.js |

## 3. Classifier
- `MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3))` → GlobalAveragePooling2D → Dropout(0.3) → Dense(N, softmax).
- Input preprocessing: `tf.keras.applications.mobilenet_v2.preprocess_input` (scales to [-1, 1]).
- Augmentation: flip, rotation ±20°, zoom, brightness.
- Loss: categorical cross-entropy; optimizer Adam.
- Baseline: 3 conv blocks (Conv-BN-ReLU-MaxPool) → GAP → Dense.
- Classes: all 38 PlantVillage classes (14 crops), names read from folders → `models/class_names.json`. Class weights on (imbalanced data).
- Data: stratified 70/15/15 split, seed 42, CSVs in `data/splits/` (committed). Test split (~8,150 images) used once for final metrics.
- Saved model: `models/mobilenetv2_plantvillage.keras` + `models/class_names.json`.

## 4. Segmentation (OpenCV, HSV, H in 0–179)
1. Resize to 224x224, BGR → HSV.
2. Leaf mask: threshold on saturation/value (background is plain), morphological open/close, keep largest connected component.
3. Healthy mask: leaf pixels with H in [35, 85] (tune).
4. Infected mask = leaf AND NOT healthy.
5. `infected_pct = infected / leaf * 100`.
6. Overlay: infected pixels tinted red on original image.

## 5. Fuzzy system (skfuzzy control API)
| Variable | Universe | Sets |
|---|---|---|
| `infected_area` (in) | 0–100 % | Low trap(0,0,10,25), Medium tri(15,40,65), High trap(50,75,100,100) |
| `confidence` (in) | 0–1 | Low trap(0,0,0.5,0.7), Medium tri(0.55,0.75,0.9), High trap(0.8,0.9,1,1) |
| `severity` (out) | 0–10 | Mild trap(0,0,2,4), Moderate tri(3,5,7), Severe trap(6,8,10,10) |

Rules:
1. area Low → Mild
2. area Medium → Moderate
3. area High → Severe
4. area Low AND conf Low → Moderate
5. area Medium AND conf Low → Moderate (+ "recheck" flag)
6. area High AND conf High → Severe

Defuzzification: centroid. Label = output set with highest membership at the crisp score. Rule strengths are computed manually (min of antecedent memberships) for display.
Note: rules 1 and 4 overlap on purpose; centroid blends them, so low confidence pushes the score up (do not under-warn).

## 6. API contract (frozen, see guide 7.1)
`POST /predict` (multipart, field `file`) →
```json
{
  "disease": "Tomato___Early_blight",
  "disease_display": "Tomato - Early blight",
  "confidence": 0.96,
  "top3": [{"label": "...", "label_display": "...", "prob": 0.96}],
  "infected_pct": 34.2,
  "severity_score": 6.2,
  "severity_label": "Mild | Moderate | Severe | None | Unsure",
  "advice": "...",
  "note": null,
  "fuzzy": {
    "area_memberships": {"Low": 0.0, "Medium": 0.6, "High": 0.3},
    "rules_fired": [{"rule": "IF ...", "strength": 0.6}]
  },
  "overlay_png_base64": "data:image/png;base64,...",
  "disclaimer": "Educational project, not professional agronomy advice."
}
```
"Unsure" when confidence < 0.60 **or** segmentation finds < 3% leaf (`MIN_LEAF_PCT`, `NO_LEAF_NOTE`) → `severity_score`, `fuzzy`, `infected_pct` are null and `note` explains; overlay is the plain resized photo.
"None" (healthy, conf ≥ 0.80) → `severity_score` 0, `fuzzy` null, `infected_pct` still reported.
`fuzzy` also carries `confidence_memberships` and `severity_memberships`. `note` also carries the rule-5 "recheck" flag.
Errors: 400 `{"detail": "..."}` for bad type/size, 500 for unexpected failures.
Other endpoints: `GET /health` → `{"status":"ok","model_loaded":true,"num_classes":38}`, `GET /fuzzy/config` → MF params + rules.

## 7. Runtime
- Backend: `.venv\\Scripts\\python.exe -m uvicorn backend.main:app --port 8000` (repo root). Swagger UI at /docs. ~0.3 s per prediction on CPU.
- `src/pipeline.py` sets `TF_ENABLE_ONEDNN_OPTS=0` before importing TensorFlow (oneDNN made inference 25x slower on the dev laptop). CORS for `http://localhost:5173`.
- Frontend: `cd frontend && npm install && npm run dev`. `VITE_API_URL=http://localhost:8000`, `VITE_USE_MOCK=true|false`.
- `run_demo.bat` / `run_demo.sh` start both.

## 8. Environment
- Python 3.10–3.12 (TensorFlow requirement). On native Windows, TensorFlow is CPU-only → train on Colab GPU, run inference locally on CPU.
- Node.js 18+.
