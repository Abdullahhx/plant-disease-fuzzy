# Plant Leaf Disease Detector with Fuzzy Severity Grading

CSC-449 Neural Networks & Fuzzy Logic, Bahria University Islamabad.

Upload a leaf photo of one of 14 supported crops → a MobileNetV2 CNN classifies the crop and disease (38 PlantVillage classes, or "Unsure" for unsupported plants) → OpenCV estimates the infected area % → a fuzzy inference system grades severity (Mild / Moderate / Severe) and gives advice. React frontend + FastAPI backend.

Docs: [PROJECT_GUIDE.md](PROJECT_GUIDE.md) (full spec), [PRD.md](PRD.md), [ARCHITECTURE.md](ARCHITECTURE.md), [PHASES.md](PHASES.md), [MEMORY.md](MEMORY.md).

## Setup

Requirements: Python 3.13 (TensorFlow ≥ 2.20), Node.js 18+, Git.

```bash
# Windows (PowerShell)
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset

PlantVillage, all 38 classes (14 crops: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato). Images are not committed to Git.

1. Download `abdallahalidev/plantvillage-dataset` from Kaggle.
2. Copy all 38 class folders from its `color` folder into `data/raw/PlantLeafDisease/color/`.
3. Run the split script (Phase 1) to create `data/splits/{train,val,test}.csv` (70/15/15, stratified, seed 42). The CSVs are committed so everyone uses the same test set.

## Model file

The trained model is too large for Git. Copy `mobilenetv2_plantvillage.keras` from the Kaggle output (`plant_disease_outputs.zip` → `models/`) into `models/`. `models/class_names.json` is already in the repo.
To retrain, run `notebooks/02_train_classifier_kaggle.ipynb` on Kaggle (GPU, ~40 min).

## Running the demo

Windows: double-click **`run_demo.bat`** (or `./run_demo.sh` in Git Bash / Linux / macOS). It opens:

- Backend: http://localhost:8000 (Swagger UI at `/docs`)
- Frontend: http://localhost:5173

Or start them by hand in two terminals:

```bash
# terminal 1, repo root
.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000

# terminal 2
cd frontend
npm install
copy .env.example .env      # first time only
npm run dev
```

Click a sample leaf or drop your own photo (one leaf, plain background, JPG/PNG ≤ 5 MB).
`http://localhost:5173/?sample=tomato_early_blight.jpg` opens a sample directly.
With `VITE_USE_MOCK=true` in `frontend/.env` the UI works without the backend (canned answer).

## Tests

```bash
.venv\Scripts\python.exe -m pytest -q
```

29 tests: segmentation (synthetic leaves), fuzzy system, and API (skipped if the model file is missing).

## Results (test set, 8,146 images)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline CNN (3 conv blocks) | 71.7% | 69.6% |
| MobileNetV2, frozen base | 93.1% | 90.9% |
| **MobileNetV2, fine-tuned** | **95.9%** | **94.8%** |

Figures and tables are in [results/](results/), design decisions in [results/decisions.md](results/decisions.md).

## Repository layout

```
config.py            all tunable values (paths, thresholds, membership functions, rules)
src/data_utils.py    split + tf.data pipeline
src/model.py         MobileNetV2 and baseline CNN
src/train.py         training (run on Kaggle)
src/evaluate.py      metrics, confusion matrix, confidence analysis
src/segmentation.py  leaf + infected-area masks (OpenCV)
src/fuzzy_severity.py  fuzzy inference system (scikit-fuzzy)
src/pipeline.py      image -> classify -> segment -> fuzzy -> advice
backend/             FastAPI app
frontend/            React (Vite) app
tests/               pytest
```

## Limitations

- Works only for the 14 PlantVillage crops and their 38 classes; photos must look like PlantVillage (one leaf, plain background).
- The classifier always picks one of the 38 classes. Low confidence (< 0.60) or no leaf found (< 3% of the image) gives "Unsure", but some non-leaf pictures still get a confident wrong label.
- Infected area is measured by colour (non-green = infected), so yellowing counts as infected and olive-coloured spots (e.g. apple scab) can be missed.
- Educational project, not professional agronomy advice.
