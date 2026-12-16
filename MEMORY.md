# Project Memory (running context log)

Read this first in every new session, then [PHASES.md](PHASES.md). Update it at the end of each phase or whenever a decision is made.

## Key files
- [PROJECT_GUIDE.md](PROJECT_GUIDE.md): full spec, source of truth
- [PRD.md](PRD.md): requirements summary
- [ARCHITECTURE.md](ARCHITECTURE.md): modules, interfaces, fuzzy design, API contract
- [PHASES.md](PHASES.md): work plan with checkboxes
- `results/decisions.md`: one-line notes on each design choice (for the report)

## Current status
- **Date:** 2026-12-16
- **Deadline:** 2026-12-17
- **Current phase:** Phase 0 DONE, Phase 1 DONE (except optional outside set). Phase 2 DONE (trained on Kaggle, 41 min, TF 2.21; loads fine locally in TF 2.22, 10/10 spot check). Phase 3 (segmentation) DONE. Phase 4 (fuzzy) DONE. Phase 5 (pipeline + FastAPI) DONE, ~0.3 s/prediction. Phase 6 (React frontend) DONE, screenshots in results/screenshots/. 29 tests pass. Phase 7: run_demo scripts + README DONE; still open: outside photos (data/outside/) and team manual_check.csv. Next: 8 report/slides.
- **Test results (8,146 images):** Baseline CNN acc 71.7% / macro F1 69.6%; MobileNetV2 frozen 93.1% / 90.9%; **fine-tuned 95.9% / 94.8%**. Weakest classes: Potato healthy, Tomato Target Spot, Tomato Early blight, Corn Cercospora. Val loss still falling at last epoch → more fine-tune epochs could add ~1–2% if time allows.
- **Dataset:** `data/raw/PlantLeafDisease/color/` (38 folders, 54,305 images, smallest Potato___healthy 152, largest Orange citrus greening 5,507). Split CSVs in `data/splits/` (paths relative to RAW_DIR), `models/class_names.json` saved.
- **Model input convention:** loaders give float32 0..255 images at 224x224; the model contains augmentation + MobileNetV2 preprocess layers, so inference feeds raw resized RGB.
- **Built so far:** planning docs, folder skeleton, .gitignore, requirements.txt, config.py, README draft, results/decisions.md, `.venv` with all packages. Pushed to GitHub `main`.
- **GitHub:** https://github.com/Abdullahhx/plant-disease-fuzzy (local git user.name is `taniaseed9`, not yet confirmed by user)

## Decisions
| Date | Decision | Reason |
|---|---|---|
| 2026-12-16 | Compress 4-week plan into one day, follow PHASES.md | Deadline is tomorrow |
| 2026-12-16 | Train on **Kaggle** GPU (not Colab), run inference locally on CPU | Dataset attaches directly, background "Save & Run All", TF on Windows is CPU-only |
| 2026-12-16 | Keep fuzzy rules 1 and 4 overlapping; explain in report | Centroid blends them so low confidence raises severity |
| 2026-12-16 | **Scope changed: full PlantVillage, 38 classes / 14 crops** (was tomato only) | User wants more than one plant; "any leaf" is impossible, explained to user |
| 2026-12-16 | Add "Unsure" (conf < UNSURE_CONFIDENCE) + `note` field in API | Catch unsupported plants; also carries rule-5 recheck flag |
| 2026-12-16 | Do NOT use PlantDoc (neither training nor test) | User chose plain PlantVillage; labels mismatch, field photos break segmentation |
| 2026-12-16 | Test data = held-out stratified 15% of PlantVillage (~8,150) + small outside sanity set | Fair, fixed test set; outside set demos "Unsure" |

## Open questions (ask the user)
- [x] Full PlantVillage downloaded → data/raw/PlantLeafDisease/color/
- [ ] Is the instructor OK with scope change from tomato-only to 14 crops? (user to confirm with group)
- [ ] Training on Colab or a local NVIDIA GPU?
- [ ] Are teammates doing any part, or is Claude building everything?
- [x] Python version installed locally? Node.js installed? → 3.13 used; Node v24

## Environment notes
- OS: Windows 11, workspace `d:\Pant Leaf Disease`
- Python: use `.venv\Scripts\python.exe` (Python 3.13, TensorFlow 2.22.0, OpenCV 5.1, skfuzzy 0.5, FastAPI 0.168). Python 3.14 also installed but not used.
- Node.js v24. `gh` CLI not installed.
- **C: drive is almost full (~400 MB free).** For any pip install set `TMP`/`TEMP`/`PIP_CACHE_DIR` to D: (e.g. `D:/pip_tmp`, `D:/pip_cache`). Same risk for npm: set npm cache to D: if needed.
- **PC has 8 GB RAM, ~1.8 GB free** (page file on full C: can't grow) → local training OOMs at batch 32; local smoke test works with `--batch-size 8`. Never train locally.
- Network drops large downloads (TF wheel failed via pip at ~195 MB); use `curl -C -` resume loops for big files.

## Log
- 2026-12-16: Read PROJECT_GUIDE.md; created PRD, ARCHITECTURE, PHASES, MEMORY docs.
- 2026-12-16: Phase 3 done: Lab-colour leaf mask (background colour from border, shadows excluded), HSV green = healthy; 6 tests pass.
- 2026-12-16: Phase 2 done: Kaggle training results in models/ (not committed, large) and results/ (committed). User's downloaded copy is in plant_disease_outputs/ (git-ignored).
- 2026-12-16: Phase 1 done: split created and committed (train 38,013 / val 8,146 / test 8,146).
- 2026-12-16: Scope switched to full PlantVillage (38 classes); guide, PRD, ARCHITECTURE, PHASES, config updated.
- 2026-12-16: Phase 0 complete. Skeleton + config pushed to GitHub. venv installed (needed curl-resumed TF wheel and D: temp dirs because C: is full).
