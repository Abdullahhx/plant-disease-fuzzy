# Plant Leaf Disease Detector with Fuzzy Severity Grading

**Course:** CSC-449 Neural Networks & Fuzzy Logic, BS (CS) 8th Semester, Fall 2026
**University:** Bahria University Islamabad
**Type:** Mini course project (Assignment 4), group of 4
**Domain / Level:** Agriculture, Moderate

> This file is the single source of truth for the project. Claude Code (or any teammate) should read it fully before writing code, and keep it updated when decisions change.

---

## 1. Project summary

A user uploads a photo of a single plant leaf. The system:

1. **Classifies the disease** using a transfer-learning CNN (MobileNetV2).
2. **Estimates the infected area** (% of the leaf that is diseased) using OpenCV colour segmentation.
3. **Grades severity** (Mild / Moderate / Severe) using a fuzzy inference system.
4. **Shows advice** (for example "remove affected leaves and apply fungicide") in a React web app that talks to a FastAPI backend.

The course is *Neural Networks and Fuzzy Logic*, so the central story of the project is:

- **Neural network:** learns patterns from data (what disease is this?).
- **Fuzzy logic:** models vague human judgement (how bad is it, and what should be done?).

---

## 2. Scope (keep it small and finishable)

**In scope**
- **Full PlantVillage: 14 crops, 38 classes** (26 diseases + 12 healthy classes). *Changed 2026-12-16 from tomato-only, so the demo works for more than one plant.* Tomato only (10 classes) is the fallback if training time is short.
- **Low-confidence rejection:** if the top probability is below `UNSURE_CONFIDENCE` (config), the app says "Not confident, this plant may not be one of the 14 supported crops" and skips severity grading. This handles leaves from unsupported plants.
- Single-leaf images with plain backgrounds (PlantVillage style).
- Disease classification, infected-area estimation, fuzzy severity, React + FastAPI demo, evaluation, report, slides.

**Out of scope**
- Detecting diseases on *any* plant (no dataset covers that), real-field images with cluttered backgrounds, multiple leaves per image, mobile app, deployment to cloud.
- Training on PlantDoc or other field datasets (labels do not match and field photos break colour segmentation).
- Ground-truth severity labels (the dataset does not have them, see Section 8).

---

## 3. Tech stack

| Purpose | Tool |
|---|---|
| Language | Python 3.10+ |
| Deep learning | TensorFlow / Keras (MobileNetV2) |
| Image processing | OpenCV, NumPy |
| Fuzzy logic | scikit-fuzzy (`skfuzzy`) |
| Data handling / metrics | pandas, scikit-learn, matplotlib, seaborn |
| Backend API | FastAPI + Uvicorn (`python-multipart` for file uploads) |
| Frontend | React (Vite), Recharts for plots, `fetch` for API calls |
| Frontend runtime | Node.js 18+ and npm |
| Training environment | Google Colab (free GPU) or local machine |
| Version control | Git + GitHub |

`requirements.txt` should include: `tensorflow`, `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `scikit-fuzzy`, `matplotlib`, `seaborn`, `Pillow`, `fastapi`, `uvicorn`, `python-multipart`.

The frontend has its own `package.json` (React, Vite, Recharts) inside `frontend/`.

---

## 4. Dataset

- **Name:** PlantVillage (available on Kaggle and TensorFlow Datasets). Verify the exact source and version before downloading, as mirrors differ.
- **Size:** about 54,000 labelled leaf images across 38 classes in the full set.
- **Used here:** the **full set, all 38 classes** (Kaggle `abdallahalidev/plantvillage-dataset`, `color` folder). Crops: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato. Folder names are `Crop___Condition`; class names are read from the folders and saved to `models/class_names.json`. Every class whose name ends in `healthy` counts as healthy.
- **Classes are imbalanced** (from about 150 to 5,500 images per class). Report macro F1 as well as accuracy; consider class weights if small classes perform badly.
- **Split:** 70% train / 15% validation / 15% test (about 38,000 / 8,150 / 8,150 images), **stratified by class**, with a fixed random seed (42). Do the split once and save the file lists (`data/splits/*.csv`, committed), so every experiment uses the same test set. The test set is used **once**, for the final numbers.
- **Outside sanity set:** 10 to 20 images not from PlantVillage (own photos or web images), including a few unsupported plants, kept in `data/outside/`. Used only to demonstrate the low-confidence message and real-world behaviour, never for training or tuning.
- **Warning:** PlantVillage contains near-duplicate images of the same leaf photographed from several angles. If possible, keep such near-duplicates within one split to avoid inflated accuracy, and mention this limitation in the report.

Expected folder layout after download:

```
data/
  raw/PlantLeafDisease/color/Apple___Apple_scab/...   (all 38 class folders)
  splits/{train,val,test}.csv
  outside/                                  (small sanity set)
  processed/
    train/<class>/...
    val/<class>/...
    test/<class>/...
```

Do **not** commit the dataset to Git. Add `data/` to `.gitignore` and document the download steps in the README.

---

## 5. System design

```
          +-------------+
Leaf img ->| Preprocess  |-> 224x224, normalized
          +------+------+
                 |
       +---------+----------+
       |                    |
+------v------+      +------v--------+
| MobileNetV2 |      | OpenCV HSV    |
| classifier  |      | segmentation  |
+------+------+      +------+--------+
       |                    |
 disease + confidence   infected area %
       |                    |
       +---------+----------+
                 |
        +--------v--------+
        | Fuzzy inference |
        | (skfuzzy)       |
        +--------+--------+
                 |
   severity score + label + advice
                 |
          +------v------+
          | FastAPI     |  POST /predict (JSON)
          +------+------+
                 |
          +------v------+
          | React UI    |
          +-------------+
```

### 5.1 Disease classifier (neural network)

- **Base model:** `MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))`.
- **Head:** GlobalAveragePooling2D -> Dropout(0.3) -> Dense(num_classes, softmax).
- **Training in two phases:**
  1. Freeze the base, train only the head (about 5 to 10 epochs, lr 1e-3).
  2. Unfreeze the last 20 to 30 layers, fine-tune (about 5 to 10 epochs, lr 1e-5).
- **Augmentation:** random flip, rotation (up to 20 degrees), zoom, brightness. Apply to the training set only.
- **Loss / optimizer:** categorical cross-entropy, Adam. Use EarlyStopping on validation loss and ModelCheckpoint to keep the best weights.
- **Baseline for comparison:** a small CNN trained from scratch (3 conv blocks), same data and split.
- **Output:** predicted class, confidence (max softmax probability), and the full probability vector.

### 5.2 Infected-area estimation (OpenCV)

Goal: percentage of leaf pixels that are not healthy green.

1. Resize to 224x224 (or keep a working size and be consistent).
2. Convert BGR to HSV.
3. **Leaf mask:** separate leaf from background. PlantVillage backgrounds are fairly uniform, so threshold on saturation/value, or use Otsu on a suitable channel, then clean with morphological open/close and keep the largest connected component.
4. **Healthy mask:** pixels inside the leaf with hue in the green range (start with roughly H 35 to 85 in OpenCV's 0 to 179 scale, then tune on sample images).
5. **Infected mask:** leaf pixels that are **not** healthy green (brown, yellow, black spots).
6. `infected_pct = infected_pixels / leaf_pixels * 100`.
7. Save an overlay image (infected pixels highlighted) for the demo and the report.

Notes:
- Thresholds must be tuned by eye on 20 to 30 sample images per disease. Record the final values in `config.py`.
- Some diseases (for example yellow leaf curl virus, mosaic) show as yellowing or mottling rather than dark spots, so the green threshold matters. State this limitation in the report.

### 5.3 Fuzzy severity grading

Built with `scikit-fuzzy` (control system API).

**Inputs**
- `infected_area` (universe 0 to 100, %): membership functions **Low, Medium, High**.
  - Suggested: Low = trapezoid (0, 0, 10, 25), Medium = triangle (15, 40, 65), High = trapezoid (50, 75, 100, 100).
- `confidence` (universe 0 to 1): **Low, Medium, High** (optional second input, makes the system more interesting).
  - Suggested: Low = trapezoid (0, 0, 0.5, 0.7), Medium = triangle (0.55, 0.75, 0.9), High = trapezoid (0.8, 0.9, 1, 1).

**Output**
- `severity` (universe 0 to 10): **Mild, Moderate, Severe**.
  - Suggested: Mild = trapezoid (0, 0, 2, 4), Moderate = triangle (3, 5, 7), Severe = trapezoid (6, 8, 10, 10).

**Rules (starting set, refine during testing)**
1. IF area is Low THEN severity is Mild.
2. IF area is Medium THEN severity is Moderate.
3. IF area is High THEN severity is Severe.
4. IF area is Low AND confidence is Low THEN severity is Moderate (uncertain, do not under-warn).
5. IF area is Medium AND confidence is Low THEN severity is Moderate, flag "recheck with another photo".
6. IF area is High AND confidence is High THEN severity is Severe.

**Defuzzification:** centroid. Final severity label = the output set with the highest membership at the crisp score.

**Special cases (checked before fuzzy grading):**
- If the top confidence is below `UNSURE_CONFIDENCE`, skip fuzzy grading, set `severity_label` to `"Unsure"` and `note` to "Not confident, this plant may not be one of the 14 supported crops. Try a clearer photo of a single leaf."
- If the classifier predicts any *healthy* class with high confidence, skip fuzzy grading and return "No disease detected".

**Advice table** (keep short and generic; do not present as professional agronomy advice):

| Severity | Advice |
|---|---|
| Mild | Monitor the plant, remove the few affected leaves, improve airflow. |
| Moderate | Remove affected leaves, avoid overhead watering, consider a suitable fungicide or treatment for the detected disease. |
| Severe | Isolate or remove heavily infected plants, apply treatment promptly, consult a local agriculture expert. |

### 5.4 Backend API (FastAPI)

A thin wrapper around `pipeline.predict()`. It must not contain any model, segmentation or fuzzy logic of its own.

- **Startup:** load the Keras model and build the fuzzy system **once** (FastAPI lifespan/startup event), then warm up with a dummy image so the first demo request is not slow.
- **Endpoints**
  - `GET /health` returns `{"status": "ok"}` (use it to test the connection early).
  - `POST /predict` takes `multipart/form-data` with one field `file` (jpg/png) and returns the JSON in Section 7.1.
  - `GET /fuzzy/config` (optional) returns membership function parameters and rules, so the frontend can draw the plots without hard-coding numbers.
- **Validation:** accept only jpg/png, max 5 MB. Return HTTP 400 with a clear message otherwise.
- **CORS:** enable `CORSMiddleware` for `http://localhost:5173` (the Vite dev server).
- **Overlay image:** convert the NumPy overlay to a PNG and return it as a base64 data URL string.
- **Run:** `uvicorn backend.main:app --reload --port 8000` from the repo root.

### 5.5 Frontend (React + Vite)

Single-page app in `frontend/`, calling the API at `VITE_API_URL` (default `http://localhost:8000`).

- **Components**
  - `UploadBox`: drag-and-drop or file picker, plus clickable sample leaves from `public/samples/`.
  - `ResultCard`: disease name, confidence, top-3 predictions as bars.
  - `OverlayCompare`: original image and infected-area overlay side by side, with the infected % shown.
  - `SeverityGauge`: 0 to 10 colour bar with the Mild / Moderate / Severe label.
  - `FuzzyPanel`: Recharts line plots of the membership functions with a marker at the current input value, and the list of rules that fired with their strengths. This is the part that ties the demo to the course, so make it clear.
  - `AdviceBanner`: advice text plus the disclaimer "Educational project, not professional agronomy advice."
- **States:** always handle loading, error (API down, bad file) and empty states.
- **Mock mode:** with `VITE_USE_MOCK=true`, `api.js` returns a canned response, so the UI can be built before the model is ready.
- **Config:** keep the API URL in `frontend/.env` (git-ignored) and commit a `.env.example`.

### 5.6 Running the demo locally

```bash
# terminal 1 (repo root)
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000

# terminal 2
cd frontend
npm install
npm run dev        # opens http://localhost:5173
```

Add a `run_demo.sh` (and `run_demo.bat` for Windows) that starts both, and put these steps in the README.
---

## 6. Evaluation plan

**Classifier**
- Accuracy, precision, recall, F1 (macro and per class) on the held-out test set.
- Confusion matrix and training/validation curves.
- Comparison table: baseline CNN vs MobileNetV2 (frozen) vs MobileNetV2 (fine-tuned).

**Infected-area estimation**
- Visual check on a sample grid (original, mask, overlay).
- Manual sanity check: group members estimate infected % by eye for 20 to 30 leaves and compare with the algorithm (report correlation or mean absolute difference).

**Fuzzy severity**
- Show 5 to 10 example leaves near category boundaries, and compare fuzzy output vs a hard-threshold rule (for example <20% mild, 20 to 50% moderate, >50% severe). Explain where the fuzzy output behaves more sensibly.
- Agreement check: group members rate the same 20 to 30 leaves as Mild/Moderate/Severe independently, then compute agreement with the fuzzy output.

**Honest limitations to include in the report**
- PlantVillage has no severity labels, so severity accuracy cannot be computed against ground truth. Validation is by self-labelled agreement only.
- Lab-style images with plain backgrounds, so performance on real field photos will be lower.
- Near-duplicate images can inflate test accuracy.

---

## 7. Repository structure

```
plant-disease-fuzzy/
├── PROJECT_GUIDE.md          <- this file
├── README.md                 <- setup + run instructions
├── requirements.txt
├── .gitignore                <- data/, models/*.h5 (large), __pycache__, node_modules/, frontend/dist/, .env
├── config.py                 <- paths, class names, image size, HSV thresholds, seeds
├── data/
│   ├── raw/
│   └── processed/{train,val,test}/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_classifier.ipynb
│   ├── 03_infected_area_tuning.ipynb
│   └── 04_fuzzy_design.ipynb
├── src/
│   ├── data_utils.py         <- split, loaders, augmentation
│   ├── model.py              <- MobileNetV2 + baseline CNN builders
│   ├── train.py              <- training script (two-phase)
│   ├── evaluate.py           <- metrics, confusion matrix, plots
│   ├── segmentation.py       <- leaf mask + infected % + overlay
│   ├── fuzzy_severity.py     <- skfuzzy system + advice mapping
│   └── pipeline.py           <- end-to-end predict(image) -> dict
├── backend/
│   ├── main.py               <- FastAPI app (/health, /predict, /fuzzy/config)
│   └── schemas.py            <- Pydantic response models
├── frontend/                 <- React (Vite) app
│   ├── package.json
│   ├── .env.example          <- VITE_API_URL=http://localhost:8000
│   ├── public/samples/       <- bundled demo leaf images
│   └── src/
│       ├── App.jsx
│       ├── api.js            <- calls POST /predict (and mock mode)
│       └── components/       <- UploadBox, ResultCard, OverlayCompare,
│                                SeverityGauge, FuzzyPanel, AdviceBanner
├── models/                   <- saved weights (not committed if large)
├── results/                  <- figures, tables, logs
└── report/                   <- report draft, slides
```

**Key interface (keep stable so teammates can work in parallel):**

```python
# src/pipeline.py
def predict(image_path_or_array) -> dict:
    return {
        "disease": str,            # e.g. "Tomato___Early_blight"
        "confidence": float,       # 0..1
        "infected_pct": float,     # 0..100
        "severity_score": float,   # 0..10
        "severity_label": str,     # "Mild" | "Moderate" | "Severe" | "None" | "Unsure"
        "note": str | None,        # e.g. low-confidence message or "recheck" flag
        "advice": str,
        "overlay": np.ndarray,     # image with infected region highlighted
        "top3": list,              # [{"label": str, "prob": float}, ...]
        "fuzzy": dict,             # memberships + rules fired (see 7.1)
    }
```

### 7.1 API contract (`POST /predict`)

Request: `multipart/form-data`, field `file` (jpg/png, max 5 MB).

Response (200):

```json
{
  "disease": "Tomato___Early_blight",
  "disease_display": "Tomato Early Blight",
  "confidence": 0.96,
  "top3": [
    {"label": "Tomato___Early_blight", "prob": 0.96},
    {"label": "Tomato___Late_blight", "prob": 0.03},
    {"label": "Tomato___Target_Spot", "prob": 0.01}
  ],
  "infected_pct": 34.2,
  "severity_score": 6.2,
  "severity_label": "Moderate",
  "advice": "Remove affected leaves, avoid overhead watering, ...",
  "note": null,
  "fuzzy": {
    "area_memberships": {"Low": 0.0, "Medium": 0.6, "High": 0.3},
    "rules_fired": [
      {"rule": "IF area is Medium THEN severity is Moderate", "strength": 0.6}
    ]
  },
  "overlay_png_base64": "data:image/png;base64,..."
}
```

Errors: HTTP 400 `{"detail": "message"}` for a bad file type or size, HTTP 500 for unexpected failures. For a healthy leaf, `severity_label` is `"None"` and `infected_pct` may still be returned. For a low-confidence prediction, `severity_label` is `"Unsure"`, `severity_score` is `null`, `fuzzy` is `null`, and `note` explains why. `note` also carries the rule 5 "recheck with another photo" flag. (`note` and `"Unsure"` added 2026-12-16 with the switch to 38 classes.)

Treat this contract as frozen. If a field must change, update this guide, `backend/schemas.py` and the frontend in the same commit.

---

## 8. Team split (4 members)

| Member | Role | Main deliverables |
|---|---|---|
| 1 | Data & preprocessing, then backend | Download full PlantVillage (38 classes), stratified split, augmentation, data exploration notebook; then the FastAPI `/predict` wrapper around `pipeline.py` |
| 2 | Neural network | MobileNetV2 two-phase training, baseline CNN, metrics, confusion matrix, saved model |
| 3 | Image processing | HSV segmentation, infected % function, overlay, threshold tuning, manual comparison sample |
| 4 | Fuzzy system & frontend | Membership functions, rules, advice mapping, React UI (upload, results, fuzzy plots), connects to the API |

If someone in the group already knows React, give them the frontend and let member 4 focus on the fuzzy system and the `/fuzzy/config` endpoint.

Everyone contributes to the report and slides (each writes the section on their own part). Meet briefly at each milestone to agree on interfaces.

---

## 9. Suggested timeline

| Phase | Work | Rough time |
|---|---|---|
| 1 | Proposal approved, dataset downloaded, repo created | Days 1 to 3 |
| 2 | Data pipeline + baseline CNN + segmentation prototype + fuzzy prototype + React skeleton on mock data (in parallel) | Week 1 to 2 |
| 3 | MobileNetV2 training and fine-tuning, tuned thresholds, finalised fuzzy rules | Week 2 to 3 |
| 4 | Integration (`pipeline.py`), FastAPI endpoint, connect React to the real API, evaluation | Week 3 to 4 |
| 5 | Report, slides, demo rehearsal | Final week |

Adjust to the real deadlines given by the instructor.

---

## 10. Deliverables checklist

- [ ] Approved proposal (idea sign-up sheet, first approved proposal gets priority)
- [ ] Working code in GitHub repo with README
- [ ] Trained model + evaluation results
- [ ] Fuzzy system with documented membership functions and rules
- [ ] React + FastAPI demo with run instructions in the README (plus a backup screen recording)
- [ ] Project report (problem, dataset, methods, results, limitations, conclusion)
- [ ] Presentation slides and live demo

---

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Segmentation fails on yellowing or mottled diseases | Tune thresholds per disease, show failure cases honestly, consider using the predicted disease to pick a threshold preset |
| Very high accuracy (99%+) looks suspicious | Explain near-duplicate leakage, test on a few outside images (own photos or web images) as a sanity check |
| Colab disconnects during training | Save checkpoints to Drive each epoch, use EarlyStopping |
| Fuzzy part feels disconnected from the network | Use classifier confidence as a fuzzy input, and show rule firing in the demo |
| Uploaded leaf is from an unsupported plant | Low-confidence threshold returns "Unsure"; demonstrate it with the outside sanity set; state the limitation in the report |
| 38-class training too slow on Colab | Fewer epochs, smaller fine-tune depth; fallback to tomato only (10 classes) |
| Time runs short | Drop to tomato only (10 classes), drop the confidence input, keep the core pipeline. Last-resort fallback: a one-file Streamlit page that calls `pipeline.predict()` directly |
| CORS or port errors between React and FastAPI | Enable `CORSMiddleware` for `http://localhost:5173`, keep URLs in `.env`, test `/health` from the frontend early |
| Slow first prediction (model load) | Load the model once at API startup and warm it up with a dummy image |
| Two servers to start on demo day | Provide `run_demo.sh` / `run_demo.bat`, start everything before the presentation, keep a screen recording as backup |

---

## 12. Instructions for Claude Code

When working in this repository:

1. Read this file first. Follow the structure in Section 7 and keep the `predict()` interface in Section 7 unchanged unless asked.
2. Put every tunable value (paths, class list, image size, HSV thresholds, seeds, membership function parameters) in `config.py`, not scattered in code.
3. Use a fixed random seed (42) for splits and training so results are reproducible.
4. Never train or tune on the test set. Use the validation set for all decisions.
5. Write small, testable functions with docstrings. Add quick sanity tests for `segmentation.py` and `fuzzy_severity.py` (for example: a fully green leaf gives about 0% infected, a fully brown leaf gives a high percentage).
6. Do not commit datasets or large model files. Document how to download or regenerate them in the README.
7. When making a design choice (thresholds, rules, hyperparameters), add a one-line note in the relevant notebook or in `results/decisions.md`, so the report can explain it later.
8. Explain code in simple terms. The team is learning this material and needs to present and defend every part.
9. If something in this guide seems wrong or impossible (for example a dataset path or library API), say so and suggest a fix rather than silently changing the plan.
10. The backend only calls `pipeline.predict()` and formats the result. Do not duplicate model, segmentation or fuzzy logic in `backend/`. Load the model once at startup.
11. Keep the API response shape in Section 7.1 stable. If a field must change, update the guide, `backend/schemas.py` and the frontend together.
12. Validate uploads (jpg/png, max 5 MB) and return clear error messages. The frontend must show loading and error states.
13. Build the frontend against mock mode first (`VITE_USE_MOCK=true`), then switch to the real API.
14. Keep API URLs and ports in `.env` files. Commit `.env.example`, never `.env`.

---

## 13. Useful references (verify current links)

- PlantVillage dataset (Kaggle / TensorFlow Datasets)
- Keras Applications: MobileNetV2 and the transfer learning guide
- scikit-fuzzy control system tutorial
- OpenCV colour spaces and morphological operations docs
- FastAPI documentation (file uploads, CORS, lifespan events)
- React and Vite documentation, Recharts documentation
