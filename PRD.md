# PRD: Plant Leaf Disease Detector with Fuzzy Severity Grading

**Course:** CSC-449 Neural Networks & Fuzzy Logic (Assignment 4), Bahria University Islamabad, group of 4
**Deadline:** 2026-12-17
**Full spec:** [PROJECT_GUIDE.md](PROJECT_GUIDE.md) (the source of truth; this PRD summarises it)

## 1. Problem
Farmers and students cannot easily tell which disease a crop leaf has, or how bad it is. We want a simple tool that identifies the disease from one photo and says how severe it is in human terms (Mild / Moderate / Severe), with basic advice.

## 2. Goal (course story)
- **Neural network** learns patterns from data: *which disease is this?*
- **Fuzzy logic** models vague human judgement: *how bad is it, what should be done?*

## 3. Users
- Course instructor / evaluators (live demo + report).
- Team members (must be able to explain every part).

## 4. Functional requirements
| ID | Requirement |
|---|---|
| F1 | User uploads one leaf image (jpg/png, max 5 MB) or clicks a bundled sample. |
| F2 | System predicts the crop + disease among 38 PlantVillage classes (14 crops) with MobileNetV2, with confidence and top-3 predictions. |
| F2b | If top confidence < `UNSURE_CONFIDENCE`, return "Unsure" with a note that the plant may not be supported; skip severity. |
| F3 | System estimates infected area % using OpenCV HSV segmentation and returns an overlay image. |
| F4 | Fuzzy system (inputs: infected area, confidence) outputs severity score 0–10 and label Mild/Moderate/Severe. |
| F5 | Any healthy class with high confidence → skip fuzzy, return "No disease detected" (`severity_label = "None"`). |
| F6 | Advice text per severity, plus disclaimer "Educational project, not professional agronomy advice." |
| F7 | UI shows membership function plots with current input marked and the rules that fired with strengths. |
| F8 | Invalid uploads return HTTP 400 with a clear message; UI shows loading, error and empty states. |

## 5. Non-functional requirements
- Runs locally: FastAPI on port 8000, React (Vite) on port 5173.
- Model loaded once at startup and warmed up; prediction under ~2 s on CPU.
- Reproducible: seed 42, fixed 70/15/15 stratified split saved to file lists.
- All tunables in `config.py`. No dataset or large model files in Git.

## 6. Scope
**In:** Full PlantVillage, 38 classes / 14 crops (fallback: tomato only, 10 classes), low-confidence "Unsure" rejection, plain-background single leaf images, classifier + segmentation + fuzzy + web demo + evaluation + report + slides.
**Out:** Detecting *any* plant, field photos with clutter, multiple leaves, training on PlantDoc, mobile app, cloud deployment, ground-truth severity labels.

**Test data:** stratified, held-out 15% of PlantVillage (~8,150 images, seed 42, used once for final metrics) + a small outside sanity set (10–20 non-PlantVillage images incl. unsupported plants) for the demo and report.

## 7. Success criteria
- Fine-tuned MobileNetV2 beats the baseline CNN on the test set (accuracy, macro F1); confusion matrix and curves saved.
- Segmentation sanity tests pass (green leaf ≈ 0%, brown leaf high %).
- Fuzzy outputs shown to behave more sensibly than hard thresholds near boundaries (5–10 examples).
- End-to-end demo works from upload to advice, with a backup screen recording.

## 8. Known limitations (must appear in report)
- No severity ground truth → severity validated only by team self-labelled agreement.
- Lab images → lower accuracy on real field photos.
- Near-duplicate images in PlantVillage can inflate test accuracy.
- Yellowing/mottling diseases (yellow leaf curl, mosaic) are harder to segment by colour.
- Only 14 crops are supported; the "Unsure" threshold catches many but not all unsupported leaves (a classifier can be confidently wrong).
- Classes are imbalanced (~150 to ~5,500 images); macro F1 reported alongside accuracy.

## 9. Deliverables
Repo + README, trained model + evaluation, documented fuzzy system, React + FastAPI demo, report, slides, screen recording.
