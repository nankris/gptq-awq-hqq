# Unstructured-noise null for the score-gap pattern

Question: would structure-free noise on BF16's saved option scores, large enough to change as many answers as each quantizer did, produce the same concentration of correctness flips in the lowest-gap quarter and the same net loss? Rule frozen in `PLAN.md` ("2026-10-26 second pass") before scoring.

Run: `python noise-null-control/run.py --output noise-null-control/results` from the repo root (11 s, 84 MiB, 2 threads). Inputs: `quant-noninferiority/results/*_predictions.json`, `decision-stability/results/items.csv` (quartile column). Outputs: `results/summary.json`, `results/provenance.json`, `console.log`, `noise-null-table.png`.

Primary null: iid N(0, s^2) per option, s fitted per recipe so the mean answer-change rate matches (GPTQ 11.06%, AWQ 10.31%, HQQ 13.31%); 500 replicates, seed 20261026. Secondary null: sd proportional to each item's score sd.

Result (primary): lowest-gap flip rate observed 24.5/24.0/27.0% vs noise 25.1/24.1/27.5%, all inside the noise 95% range. Highest-gap flips: noise ~0.00-0.01% vs observed 0.13/0.05/0.13% (outside the range, by a handful of questions). Net change: GPTQ -0.90 vs noise -1.58 [-1.90, -1.21]; AWQ -0.97 vs -1.35 [-1.67, -0.98]; HQQ -2.43 vs -2.35 [-2.75, -1.95] (inside). Secondary null: highest-gap flips 0.5-2.1% vs observed under 0.15%, and net loss larger than observed for all three.

Reading under the frozen rule: the highest-gap statistic is missed by the primary null for all three recipes, which the rule counts as "specific to quantization". That miss is 2-5 questions, and the secondary null misses in the opposite direction, so the article does not claim specificity; it says the concentration is what a perturbation of that size gives. Limits: noise is iid and homoscedastic, matching uses one statistic, no mechanism claim.
