# Phases (compressed one-day plan)

Deadline: **2026-12-17**. Tick boxes as work is done and update [MEMORY.md](MEMORY.md) at the end of each phase.
Training is the slowest step, so Phase 2 starts as early as possible and runs in the background while Phases 3–6 are built.

---

## Phase 0: Repo setup
- [x] `git init`, `.gitignore` (data/, models/*.h5, models/*.keras, __pycache__, node_modules/, frontend/dist/, .env)
- [x] Folder structure from guide Section 7
- [x] `requirements.txt`
- [x] `config.py` with all tunables
- [x] Python venv created and packages installed (Python 3.13, TF 2.22) — DONE 2026-12-16
**Done when:** `python -c "import tensorflow, cv2, skfuzzy, fastapi"` works.

## Phase 1: Data
- [x] Download PlantVillage (Kaggle `abdallahalidev/plantvillage-dataset`, `color` folder), copy **all 38 class folders** → `data/raw/PlantLeafDisease/color/` (save download to D:, C: is full)
- [x] `src/data_utils.py`: read classes, save `models/class_names.json`, stratified 70/15/15 split, seed 42, save `data/splits/*.csv`, class weights → 54,305 images: train 38,013 / val 8,146 / test 8,146
- [x] Class counts table + chart → `results/class_counts.csv`, `results/class_counts.png`
- [ ] Collect 10–20 outside images (own photos / web, incl. unsupported plants) → `data/outside/`
**Done when:** split CSVs exist and class counts are recorded.

## Phase 2: Classifier (Kaggle GPU)
- [x] `src/model.py` (MobileNetV2 + baseline CNN)
- [x] `src/train.py` + `notebooks/02_train_classifier_kaggle.ipynb` (Kaggle-ready; smoke-tested locally)
- [x] Train baseline CNN (few epochs)
- [x] Train MobileNetV2 phase 1 (frozen) and phase 2 (fine-tune)
- [x] `src/evaluate.py` written; [x] results produced (Kaggle, 41 min): metrics, confusion matrix, curves, comparison table → `results/`
- [x] Tune `UNSURE_CONFIDENCE` on validation set (kept 0.60) [ ] re-check with outside set
- [x] Download `models/mobilenetv2_plantvillage.keras` + `models/class_names.json`
**Done when:** test metrics table for all 3 models is saved.

## Phase 3: Segmentation
- [x] `src/segmentation.py` (leaf mask, infected mask, %, overlay)
- [x] Tune thresholds on validation samples, record in `config.py` + `results/decisions.md`
- [x] Sanity tests: `tests/test_segmentation.py` (6 pass)
- [x] Sample grid → `results/segmentation_samples.png`; manual-check sheet → `results/manual_check_sheet.png` + `manual_check.csv` (team fills in, Phase 7)
**Done when:** tests pass and grid looks sensible.

## Phase 4: Fuzzy system
- [x] `src/fuzzy_severity.py` (MFs, 6 rules, centroid, label, rules fired, advice)
- [x] Sanity tests: `tests/test_fuzzy.py`
- [x] MF plots + fuzzy vs hard-threshold comparison table → `results/`
**Done when:** tests pass and comparison table is saved.

## Phase 5: Pipeline + Backend
- [x] `src/pipeline.py` `predict()` (Unsure + Healthy special cases)
- [x] `backend/schemas.py`, `backend/main.py` (lifespan load + warm-up, /health, /predict, /fuzzy/config, CORS, validation)
- [x] Test with curl / Swagger UI at `http://localhost:8000/docs`
**Done when:** `/predict` returns the contract JSON for a real image.

## Phase 6: Frontend
- [x] Vite React app in `frontend/`, `.env.example`
- [x] `api.js` with mock mode
- [x] Components: UploadBox, ResultCard, OverlayCompare, SeverityGauge, FuzzyPanel, AdviceBanner
- [x] Loading / error / empty states
- [x] Sample leaves in `public/samples/` (7 test-set images, `?sample=<file>` auto-loads one)
**Done when:** UI works in mock mode, then against the real API.

## Phase 7: Integration + evaluation
- [x] `run_demo.bat` / `run_demo.sh`
- [~] End-to-end test on every sample (done: all 7 samples correct) + 2–3 outside images (needs team photos in data/outside/)
- [ ] Manual checks (reduced to ~10 leaves): infected % by eye vs algorithm; severity agreement
- [x] README with setup, dataset download, run steps
**Done when:** demo runs from one script and README is complete.

## Phase 8: Report, slides, recording
- [ ] Report: problem, dataset, methods (NN, segmentation, fuzzy), results, limitations, conclusion
- [ ] Slides
- [ ] Backup screen recording of the demo
**Done when:** all deliverables in guide Section 10 are ticked.

---

### Cut list if time runs short (in order)
1. Drop `/fuzzy/config` (hard-code MF params in frontend).
2. Reduce epochs; skip baseline fine-tuning comparisons beyond one run.
3. Switch to tomato only (`CROP_FILTER = ["Tomato"]`, 10 classes).
4. Drop confidence input from fuzzy system.
5. Replace React with a one-file Streamlit page calling `pipeline.predict()`.
