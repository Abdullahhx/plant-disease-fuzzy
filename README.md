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

## Running the demo

Added in Phase 5–7 (`run_demo.bat` starts backend on :8000 and frontend on :5173).
