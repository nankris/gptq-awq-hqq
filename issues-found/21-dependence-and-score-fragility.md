# Subject dependence and scorer uncertainty remain material

## Evidence
`decision-stability/results/summary.json` widens HQQ's item-weighted interval to [-3.78, -1.52] pp when MMLU subjects are resampled as clusters. Its one-point failure survives. Equal dataset weighting produces a direct HQQ-minus-GPTQ cluster interval crossing zero. Rankings must specify the estimand.

Close-call exclusion leaves GPTQ's net loss near -0.90 pp because gains and losses mostly cancel in the lowest-gap quartile. This is a conditional diagnostic, not a causal intervention or a validated confidence filter.

The bounded-score analysis reports uncertified argmax fractions under hypothetical perturbation limits. It does not establish actual scorer error. Existing three-item batch checks remain insufficient to validate every prediction.

## Fix/status
Article reports cluster sensitivity, distinguishes net loss from churn, and limits claims to the recorded scorer. Expanded model inference validation and calibration-seed replication remain unperformed. No inference errors were established by this analysis.
