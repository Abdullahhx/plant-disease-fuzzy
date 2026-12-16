# Design decisions log

One line per decision, so the report can explain it later.

| Date | Area | Decision | Reason |
|---|---|---|---|
| 2026-12-16 | Environment | Python 3.13 + TensorFlow ≥ 2.20 | TF now ships 3.13 wheels; already installed on dev PC |
| 2026-12-16 | Training | Train on Colab GPU, infer locally on CPU | TF on native Windows is CPU-only |
| 2026-12-16 | Training | 5 + 5 epochs (frozen + fine-tune), patience 3 | One-day deadline; EarlyStopping guards quality |
| 2026-12-16 | Data | Commit split CSVs, not images | Same test set for every teammate and experiment |
| 2026-12-16 | Fuzzy | Keep overlapping rules 1 and 4 | Low confidence pushes severity up (do not under-warn) |
| 2026-12-16 | Fuzzy | Healthy with confidence ≥ 0.80 skips fuzzy | Guide special case; threshold is tunable in config.py |
| 2026-12-16 | Scope | Full PlantVillage, 38 classes / 14 crops instead of tomato only | Broader demo; same dataset download; segmentation and fuzzy are crop-agnostic |
| 2026-12-16 | Classifier | "Unsure" when top confidence < 0.60 (to be tuned) | A closed-set classifier always picks a class; this flags likely unsupported plants |
| 2026-12-16 | Data | Class weights on | Class sizes range ~150 to ~5,500 images |
| 2026-12-16 | Data | PlantDoc not used | Label mismatch; field photos break colour segmentation; time |
| 2026-12-16 | Training | Kaggle notebook instead of Colab | Dataset attaches directly; background commit runs survive closing the browser |
| 2026-12-16 | Model | Augmentation + Rescaling layers inside the model | Saved .keras contains all preprocessing; app feeds raw 224x224 RGB |
| 2026-12-16 | Model | BatchNorm kept frozen during fine-tuning (base called with training=False) | Keras transfer-learning guide; avoids destroying pretrained statistics |
| 2026-12-16 | Evaluation | Unsure threshold chosen from validation-set confidence table, never test | No tuning on test set |
| 2026-12-16 | Classifier | Keep UNSURE_CONFIDENCE = 0.60 | Val set: flags 3.5% of images, catches 43% of wrong predictions, accuracy on kept 97.4%; 0.7 would flag 5.6% of valid leaves |
| 2026-12-16 | Segmentation | Leaf mask by Lab colour distance from border-estimated background (not plain HSV saturation) | Saturation-only mask included purple backgrounds and shadows; shadows are darker background, same colour |
| 2026-12-16 | Segmentation | Blue/purple hues (H 100–165) never leaf; saturation ≥ 75 always counts as leaf | Removes shadows on purple backgrounds; keeps dead brown tissue that is close to background colour |
| 2026-12-16 | Segmentation | Yellow (chlorotic) tissue counts as infected; healthy = H 35–85 | Yellowing is a symptom; consequence: strongly yellowed leaves get very high % (e.g. Septoria 89%) |
| 2026-12-16 | Segmentation | Known weak cases: Apple scab (olive spots ≈ green), yellow-green YLCV leaves | Colour-only method; state in report limitations |
| 2026-12-16 | Fuzzy | Label = output set with highest membership at the centroid score | Consistent with the score shown in the gauge; ties near 3.5/6.5 resolve to the closer set |
| 2026-12-16 | Fuzzy | New ControlSystemSimulation per call; ControlSystem built once | Simulation objects keep state, so one per request is safe for the API |
| 2026-12-16 | Fuzzy | "Recheck" note shown only when its rule fires with strength ≥ 0.2 | Avoids warning on a tiny, meaningless rule activation |
| 2026-12-16 | Fuzzy | Fuzzy vs crisp: differs only near boundaries (21% → Mild 3.3, 51% → Moderate 5.2) | Smooth transition instead of a jump at 20%/50%; see results/fuzzy_vs_crisp.csv |
| 2026-12-16 | Pipeline | Disable TensorFlow oneDNN (TF_ENABLE_ONEDNN_OPTS=0) for local inference | MobileNetV2 call took 4.7 s with oneDNN on i5-8265U, 0.19 s without; same outputs |
| 2026-12-16 | Pipeline | Unsure: no segmentation/fuzzy, infected_pct null; healthy ≥ 0.80: score 0, infected % still shown | Do not grade severity of a leaf we cannot identify; healthy % is a useful sanity display |
| 2026-12-16 | Pipeline | Apply EXIF rotation before resizing | Phone photos are often stored sideways |
| 2026-12-16 | API | Model loaded once in FastAPI lifespan + warm-up call; prediction runs in a threadpool | First TF call is slow; CPU work must not block the event loop |
| 2026-12-16 | Evaluation | Pipeline spot check: 57/60 random test images correct, 3 flagged Unsure | Consistent with 95.9% test accuracy |
| 2026-12-16 | Pipeline | Extra Unsure rule: segmentation must find ≥ 3% leaf (MIN_LEAF_PCT) | Softmax always picks a class: plain grey image → "Corn healthy 99.9%". 3% flags 5/1500 (0.33%) real val leaves; catches blank/grey/white/checker images. Does NOT catch every non-leaf (a red disc on white → "Soybean healthy 89%"): report limitation |
| 2026-12-16 | Frontend | FuzzyPanel redraws the clipped + aggregated output shape in the browser from /fuzzy/config + rules_fired | Shows the whole Mamdani chain (fuzzify → rules min → aggregate max → centroid) for the demo |
| 2026-12-16 | Frontend | Unsure result shows the classifier's top class greyed out as "Best guess · not reliable" | A confident-looking diagnosis next to "Unsure" would mislead |
| 2026-12-16 | Frontend | Sample leaves are test-set images the model classifies correctly, chosen to cover Mild / Moderate / Severe / healthy | Reliable live demo; never used for training or tuning |
