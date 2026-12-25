# Dataset controls and subject influence

Retrospective CPU checks on the saved per-question predictions (`decision-stability/results/items.csv`, 15,214 questions). No new model inference. Rules were frozen in [PLAN.md](../PLAN.md) (section 2026-10-25) before the full run, but the pooled results were already known.

- `analyze.py` — within-dataset gap quartiles (MMLU 14,042; ARC 1,172), Wilson churn intervals, paired multinomial bootstrap (20,000 draws, seed 20261025) after removing each dataset's lowest quarter, and leave-one-subject-out influence over 57 MMLU subjects.
- `results/` — summary.json, quartiles.csv, influence.csv, assignments.csv, bootstrap.npz, provenance.json (0.22 s, 61 MiB peak).
- `render.py`, `figures/` — the two tables used in the article.
- `pilot/` — 200-draw pilot (not for publication). `failed-serialization-run/` — first full attempt, which crashed writing JSON (NumPy bool); kept untouched, fixed with `bool()`.

Run from the repo root: `python dataset-controls/analyze.py --output dataset-controls/results`.

## Outcome against the frozen rules
- Concentration supported in BOTH datasets for GPTQ, AWQ and HQQ (lowest-quarter lower bound > highest-quarter upper bound).
- HQQ point estimate stays below -1 pp after every single-subject deletion (range -2.54 to -1.81): robust.
- GPTQ ranges -1.05 to -0.73 and AWQ -1.15 to -0.79 under deletion; no change to their unresolved verdicts.
- ARC retained-set losses are about zero; its net loss sits in its closest quarter. ARC quarters have 293 items, so intervals are wide.

Limits: items treated as independent in the bootstrap; deletion range is descriptive, not a CI; one checkpoint, one quantization run per recipe.
