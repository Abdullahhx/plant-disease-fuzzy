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
- **Current phase:** Phase 0 (not started)
- **Built so far:** only planning docs (PROJECT_GUIDE, PRD, ARCHITECTURE, PHASES, MEMORY). No code, no dataset, no model.

## Decisions
| Date | Decision | Reason |
|---|---|---|
| 2026-12-16 | Compress 4-week plan into one day, follow PHASES.md | Deadline is tomorrow |
| 2026-12-16 | Train on Google Colab GPU, run inference locally on CPU | TensorFlow on native Windows is CPU-only |
| 2026-12-16 | Keep fuzzy rules 1 and 4 overlapping; explain in report | Centroid blends them so low confidence raises severity |

## Open questions (ask the user)
- [ ] Is PlantVillage tomato data already downloaded? Kaggle access?
- [ ] Training on Colab or a local NVIDIA GPU?
- [ ] Are teammates doing any part, or is Claude building everything?
- [ ] Python version installed locally? Node.js installed?

## Environment notes
- OS: Windows 11, workspace `d:\Pant Leaf Disease`
- Not a git repo yet (Phase 0 creates it)

## Log
- 2026-12-16: Read PROJECT_GUIDE.md; created PRD, ARCHITECTURE, PHASES, MEMORY docs.
