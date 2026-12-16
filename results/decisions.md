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
