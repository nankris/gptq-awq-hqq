# gptq-awq-hqq

GPTQ vs AWQ vs HQQ 4-bit quantization of Qwen3-8B, in two independent studies. Each folder has its own README, code, raw results, charts and verdict.

- [`original-run`](original-run/): Three 4-bit recipes (GPTQ, AWQ, HQQ) on Qwen3-8B, 400 MMLU+ARC items. **INCONCLUSIVE**
- [`quant-noninferiority`](quant-noninferiority/): Can 4-bit Qwen3-8B stay within one accuracy point? Full MMLU + ARC-Challenge, 15,214 items. **GPTQ INCONCLUSIVE, AWQ INCONCLUSIVE, HQQ DISPROVEN**
- [`issues-found`](issues-found/): known limitations of both studies, one file per issue.

- [`decision-stability`](decision-stability/): retrospective CPU checks of dataset weighting, MMLU subject dependence, close-decision churn and score fragility. See [the frozen follow-up plan](PLAN.md). No new model inference is included.
- [`dataset-controls`](dataset-controls/): within-dataset gap quartiles and leave-one-subject-out influence, again on saved predictions.
- [`noise-null-control`](noise-null-control/): unstructured score-noise null for the concentration of correctness flips in close-call items, on saved predictions.
- [`verification`](verification/): independent recomputation of the follow-up numbers, with reruns of the decision-stability and dataset-control analyses.

## License

Code and documentation in this repository are released under the [MIT License](LICENSE).
