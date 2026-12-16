# Plant Leaf Disease Detector with Fuzzy Severity Grading

CSC-449 Neural Networks & Fuzzy Logic, Bahria University Islamabad.

Upload a tomato leaf photo → a MobileNetV2 CNN classifies the disease → OpenCV estimates the infected area % → a fuzzy inference system grades severity (Mild / Moderate / Severe) and gives advice. React frontend + FastAPI backend.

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

PlantVillage, Tomato subset (10 classes). Not committed to Git.

1. Download PlantVillage from Kaggle (details added in Phase 1).
2. Copy only the `Tomato___*` class folders into `data/raw/PlantVillage/`.
3. Run the split script (Phase 1) to create `data/splits/{train,val,test}.csv`.

## Running the demo

Added in Phase 5–7 (`run_demo.bat` starts backend on :8000 and frontend on :5173).
