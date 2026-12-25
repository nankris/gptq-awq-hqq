# Number audit, 2026-10-26

Every number in `post.final.md` (text, captions and the four table/figure images) traced to saved predictions in `quant-noninferiority/results/`. Deterministic values are recomputed by `verification/recompute_numbers.py`; bootstrap intervals come from `verification/rerun-decision-stability/` and `verification/rerun-dataset-controls/`, re-runs that reproduce the saved summaries bit-for-bit (`summary.json` equal). Tolerance is rounding of the printed digits.

| claim | value in post | source | recomputed | status |
|---|---|---|---|---|
| items total | 15214 | predictions.json (recomputed) | 15214.0 | OK |
| MMLU items | 14042 | predictions.json (recomputed) | 14042.0 | OK |
| ARC items | 1172 | predictions.json (recomputed) | 1172.0 | OK |
| BF16 accuracy % | 72.79 | predictions.json (recomputed) | 72.7882 | OK |
| GPTQ accuracy % | 71.89 | predictions.json (recomputed) | 71.8877 | OK |
| AWQ accuracy % | 71.82 | predictions.json (recomputed) | 71.8154 | OK |
| HQQ accuracy % | 70.36 | predictions.json (recomputed) | 70.3628 | OK |
| GPTQ gained | 544 | predictions.json (recomputed) | 544.0 | OK |
| GPTQ lost | 681 | predictions.json (recomputed) | 681.0 | OK |
| GPTQ correctness flips % | 8.05 | predictions.json (recomputed) | 8.0518 | OK |
| GPTQ answer changes % | 11.06 | predictions.json (recomputed) | 11.0622 | OK |
| GPTQ delta pp (original) | -0.9 | predictions.json (recomputed) | -0.9005 | OK |
| AWQ gained | 488 | predictions.json (recomputed) | 488.0 | OK |
| AWQ lost | 636 | predictions.json (recomputed) | 636.0 | OK |
| AWQ correctness flips % | 7.39 | predictions.json (recomputed) | 7.3879 | OK |
| AWQ answer changes % | 10.31 | predictions.json (recomputed) | 10.3129 | OK |
| AWQ delta pp (original) | -0.97 | predictions.json (recomputed) | -0.9728 | OK |
| HQQ gained | 545 | predictions.json (recomputed) | 545.0 | OK |
| HQQ lost | 914 | predictions.json (recomputed) | 914.0 | OK |
| HQQ correctness flips % | 9.59 | predictions.json (recomputed) | 9.5899 | OK |
| HQQ answer changes % | 13.31 | predictions.json (recomputed) | 13.3101 | OK |
| HQQ delta pp (original) | -2.43 | predictions.json (recomputed) | -2.4254 | OK |
| GPTQ net answers lost | 137 | predictions.json (recomputed) | 137.0 | OK |
| MMLU weight in pooled mix % | 92.3 | predictions.json (recomputed) | 92.2966 | OK |
| calibration sequences / tokens (GPTQ) | 128 x 512 | gptq_meta.json | 128 x 512 | OK |
| calibration sequences / tokens (AWQ) | 128 x 512 | awq_meta.json | 128 x 512 | OK |
| GPTQ original CI low | -1.35 | quant-noninferiority/results/summary.json | -1.354 | OK |
| GPTQ original CI high | -0.45 | summary.json | -0.447 | OK |
| AWQ original CI low | -1.41 | quant-noninferiority/results/summary.json | -1.4066 | OK |
| AWQ original CI high | -0.55 | summary.json | -0.5456 | OK |
| HQQ original CI low | -2.91 | quant-noninferiority/results/summary.json | -2.9052 | OK |
| HQQ original CI high | -1.93 | summary.json | -1.9324 | OK |
| GPTQ cluster CI low | -1.52 | decision-stability rerun | -1.5198 | OK |
| GPTQ cluster CI high | -0.39 | decision-stability rerun | -0.3926 | OK |
| AWQ cluster CI low | -1.54 | decision-stability rerun | -1.5436 | OK |
| AWQ cluster CI high | -0.46 | decision-stability rerun | -0.4605 | OK |
| HQQ cluster CI low | -3.78 | decision-stability rerun | -3.7829 | OK |
| HQQ cluster CI high | -1.52 | decision-stability rerun | -1.5156 | OK |
| AWQ-GPTQ delta | -0.07 | rerun | -0.0723 | OK |
| AWQ-GPTQ CI low | -0.69 | rerun | -0.6895 | OK |
| AWQ-GPTQ CI high | 0.53 | rerun | 0.5312 | OK |
| HQQ-GPTQ delta | -1.52 | rerun | -1.5249 | OK |
| HQQ-GPTQ CI low | -2.93 | rerun | -2.9258 | OK |
| HQQ-GPTQ CI high | -0.45 | rerun | -0.4533 | OK |
| GPTQ equal-weight delta | -1.19 | rerun | -1.1916 | OK |
| GPTQ equal-weight CI low | -1.91 | rerun | -1.9066 | OK |
| GPTQ equal-weight CI high | -0.51 | rerun | -0.5094 | OK |
| AWQ equal-weight delta | -1.27 | rerun | -1.2699 | OK |
| AWQ equal-weight CI low | -1.91 | rerun | -1.913 | OK |
| AWQ equal-weight CI high | -0.65 | rerun | -0.6491 | OK |
| HQQ equal-weight delta | -2.14 | rerun | -2.135 | OK |
| HQQ equal-weight CI low | -3.08 | rerun | -3.083 | OK |
| HQQ equal-weight CI high | -1.3 | rerun | -1.298 | OK |
| GPTQ ARC alone delta | -1.54 | predictions.json (recomputed) | -1.5358 | OK |
| AWQ ARC alone delta | -1.62 | predictions.json (recomputed) | -1.6212 | OK |
| GPTQ Q1 flips % | 24.5 | predictions.json (recomputed) | 24.5005 | OK |
| GPTQ Q1 CI low | 23.16 | predictions.json (recomputed) | 23.16 | OK |
| GPTQ Q1 CI high | 25.89 | predictions.json (recomputed) | 25.8925 | OK |
| GPTQ Q4 flips % | 0.13 | predictions.json (recomputed) | 0.1315 | OK |
| GPTQ Q4 CI low | 0.06 | predictions.json (recomputed) | 0.0562 | OK |
| GPTQ Q4 CI high | 0.31 | predictions.json (recomputed) | 0.3074 | OK |
| GPTQ Q1 gained | 449 | predictions.json (recomputed) | 449.0 | OK |
| GPTQ Q1 lost | 483 | predictions.json (recomputed) | 483.0 | OK |
| GPTQ Q2 gained | 89 | predictions.json (recomputed) | 89.0 | OK |
| GPTQ Q2 lost | 181 | predictions.json (recomputed) | 181.0 | OK |
| quarter sizes 3,803-3,804 (Q1 / Q4) | 3,804 / 3,803 | predictions.json (recomputed) | 3,804 / 3,803 | OK |
| share of GPTQ flips in Q1 % (text: "most") | 76 | predictions.json (recomputed) | 76.0816 | OK |
| AWQ Q1 flips % | 23.97 | predictions.json (recomputed) | 23.9748 | OK |
| HQQ Q1 flips % | 27.0 | predictions.json (recomputed) | 26.9979 | OK |
| retained n after exclusion | 11410 | predictions.json (recomputed) | 11410.0 | OK |
| GPTQ retained delta | -0.9 | predictions.json (recomputed) | -0.9027 | OK |
| GPTQ retained CI low | -1.19 | rerun | -1.1919 | OK |
| GPTQ retained CI high | -0.6 | rerun | -0.6047 | OK |
| AWQ retained delta | -0.74 | predictions.json (recomputed) | -0.7362 | OK |
| AWQ retained CI low | -0.99 | rerun | -0.9904 | OK |
| AWQ retained CI high | -0.49 | rerun | -0.4908 | OK |
| HQQ retained delta | -1.77 | predictions.json (recomputed) | -1.7704 | OK |
| HQQ retained CI low | -2.14 | rerun | -2.1385 | OK |
| HQQ retained CI high | -1.42 | rerun | -1.4198 | OK |
| items.csv gap equals raw-score gap (max abs diff) | 0.0 | items.csv vs predictions | 0.0 | OK |
| MMLU quarter size | 3510 | predictions.json (recomputed) | 3510.0 | OK |
| ARC quarter size | 293 | predictions.json (recomputed) | 293.0 | OK |
| MMLU GPTQ Q1 flips % | 24.5 | recomputed / dataset-controls rerun | 24.5229 | OK |
| MMLU GPTQ Q1 CI low | 23.1 | recomputed / dataset-controls rerun | 23.1282 | OK |
| MMLU GPTQ Q1 CI high | 26.0 | recomputed / dataset-controls rerun | 25.9733 | OK |
| MMLU GPTQ Q4 flips % | 0.11 | recomputed / dataset-controls rerun | 0.114 | OK |
| MMLU GPTQ Q4 CI low | 0.04 | recomputed / dataset-controls rerun | 0.0443 | OK |
| MMLU GPTQ Q4 CI high | 0.29 | recomputed / dataset-controls rerun | 0.2927 | OK |
| MMLU GPTQ retained delta | -0.97 | recomputed / dataset-controls rerun | -0.9686 | OK |
| MMLU GPTQ retained CI low | -1.3 | recomputed / dataset-controls rerun | -1.3009 | OK |
| MMLU GPTQ retained CI high | -0.65 | recomputed / dataset-controls rerun | -0.6457 | OK |
| MMLU AWQ Q1 flips % | 24.4 | recomputed / dataset-controls rerun | 24.3805 | OK |
| MMLU AWQ Q1 CI low | 23.0 | recomputed / dataset-controls rerun | 22.9887 | OK |
| MMLU AWQ Q1 CI high | 25.8 | recomputed / dataset-controls rerun | 25.8283 | OK |
| MMLU AWQ Q4 flips % | 0.09 | recomputed / dataset-controls rerun | 0.0855 | OK |
| MMLU AWQ Q4 CI low | 0.03 | recomputed / dataset-controls rerun | 0.0291 | OK |
| MMLU AWQ Q4 CI high | 0.25 | recomputed / dataset-controls rerun | 0.251 | OK |
| MMLU AWQ retained delta | -0.71 | recomputed / dataset-controls rerun | -0.7122 | OK |
| MMLU AWQ retained CI low | -0.99 | recomputed / dataset-controls rerun | -0.9876 | OK |
| MMLU AWQ retained CI high | -0.44 | recomputed / dataset-controls rerun | -0.4368 | OK |
| MMLU HQQ Q1 flips % | 27.3 | recomputed / dataset-controls rerun | 27.2857 | OK |
| MMLU HQQ Q1 CI low | 25.8 | recomputed / dataset-controls rerun | 25.8377 | OK |
| MMLU HQQ Q1 CI high | 28.8 | recomputed / dataset-controls rerun | 28.7833 | OK |
| MMLU HQQ Q4 flips % | 0.14 | recomputed / dataset-controls rerun | 0.1425 | OK |
| MMLU HQQ Q4 CI low | 0.06 | recomputed / dataset-controls rerun | 0.0609 | OK |
| MMLU HQQ Q4 CI high | 0.33 | recomputed / dataset-controls rerun | 0.3331 | OK |
| MMLU HQQ retained delta | -1.84 | recomputed / dataset-controls rerun | -1.8422 | OK |
| MMLU HQQ retained CI low | -2.23 | recomputed / dataset-controls rerun | -2.2315 | OK |
| MMLU HQQ retained CI high | -1.44 | recomputed / dataset-controls rerun | -1.4434 | OK |
| ARC GPTQ Q1 flips % | 19.5 | recomputed / dataset-controls rerun | 19.4539 | OK |
| ARC GPTQ Q1 CI low | 15.3 | recomputed / dataset-controls rerun | 15.3288 | OK |
| ARC GPTQ Q1 CI high | 24.4 | recomputed / dataset-controls rerun | 24.3696 | OK |
| ARC GPTQ Q4 flips % | 0.0 | recomputed / dataset-controls rerun | 0.0 | OK |
| ARC GPTQ Q4 CI low | 0.0 | recomputed / dataset-controls rerun | 0.0 | OK |
| ARC GPTQ Q4 CI high | 1.29 | recomputed / dataset-controls rerun | 1.2941 | OK |
| ARC GPTQ retained delta | 0.11 | recomputed / dataset-controls rerun | 0.1138 | OK |
| ARC GPTQ retained CI low | 0.0 | recomputed / dataset-controls rerun | 0.0 | OK |
| ARC GPTQ retained CI high | 0.34 | recomputed / dataset-controls rerun | 0.3413 | OK |
| ARC AWQ Q1 flips % | 15.0 | recomputed / dataset-controls rerun | 15.0171 | OK |
| ARC AWQ Q1 CI low | 11.4 | recomputed / dataset-controls rerun | 11.3807 | OK |
| ARC AWQ Q1 CI high | 19.6 | recomputed / dataset-controls rerun | 19.5588 | OK |
| ARC AWQ Q4 flips % | 0 | recomputed / dataset-controls rerun | 0.0 | OK |
| ARC AWQ Q4 CI low | 0 | recomputed / dataset-controls rerun | 0.0 | OK |
| ARC AWQ Q4 CI high | 1.29 | recomputed / dataset-controls rerun | 1.2941 | OK |
| ARC AWQ retained delta | -0.11 | recomputed / dataset-controls rerun | -0.1138 | OK |
| ARC AWQ retained CI low | -0.34 | recomputed / dataset-controls rerun | -0.3413 | OK |
| ARC AWQ retained CI high | 0 | recomputed / dataset-controls rerun | 0.0 | OK |
| ARC HQQ Q1 flips % | 18.1 | recomputed / dataset-controls rerun | 18.0887 | OK |
| ARC HQQ Q1 CI low | 14.1 | recomputed / dataset-controls rerun | 14.1034 | OK |
| ARC HQQ Q1 CI high | 22.9 | recomputed / dataset-controls rerun | 22.9 | OK |
| ARC HQQ Q4 flips % | 0 | recomputed / dataset-controls rerun | 0.0 | OK |
| ARC HQQ Q4 CI low | 0 | recomputed / dataset-controls rerun | 0.0 | OK |
| ARC HQQ Q4 CI high | 1.29 | recomputed / dataset-controls rerun | 1.2941 | OK |
| ARC HQQ retained delta | -0.23 | recomputed / dataset-controls rerun | -0.2275 | OK |
| ARC HQQ retained CI low | -0.57 | recomputed / dataset-controls rerun | -0.5688 | OK |
| ARC HQQ retained CI high | 0 | recomputed / dataset-controls rerun | 0.0 | OK |
| ARC retained n | 879 | predictions.json (recomputed) | 879.0 | OK |
| concentration supported in both datasets (all recipes) | True | dataset-controls rerun | True | OK |
| HQQ deletion range low | -2.54 | rerun | -2.5439 | OK |
| HQQ deletion range high | -1.81 | rerun | -1.8088 | OK |
| GPTQ deletion range low | -1.05 | rerun | -1.0453 | OK |
| GPTQ deletion range high | -0.73 | rerun | -0.7347 | OK |
| HQQ largest shift subject | moral_scenarios | rerun | moral_scenarios | OK |
| HQQ largest shift pp | 0.62 | rerun | 0.6166 | OK |
| HQQ-GPTQ largest shift pp | 0.64 | rerun | 0.645 | OK |
| HQQ-GPTQ after deletion | -0.88 | rerun | -0.8799 | OK |
| subjects in MMLU | 57 | predictions.json (recomputed) | 57.0 | OK |
| GPTQ uncertified at eps=0.05 % | 2.01 | predictions.json (recomputed) | 2.0113 | OK |
| batch-check items per model | 3 for awq, bf16, gptq, hqq | *_batch_check.json | 3 for awq, bf16, gptq, hqq | OK |
| batch-check max option logprob diff | 0.44 | *_batch_check.json | 0.4423 | OK |
| batch-check predictions agree | True | *_batch_check.json | True | OK |
| bf16 model_bytes GiB (post: 5.7-5.8 for quantized) | 15.26 | summary.json | 15.2565 | OK |
| gptq model_bytes GiB (post: 5.7-5.8 for quantized) | 5.7 | summary.json | 5.6955 | OK |
| awq model_bytes GiB (post: 5.7-5.8 for quantized) | 5.7 | summary.json | 5.6904 | OK |
| hqq model_bytes GiB (post: 5.7-5.8 for quantized) | 5.77 | summary.json | 5.7664 | OK |
| AWQ eval peak GiB | 15.76 | summary.json | 15.7599 | OK |
| HQQ quant seconds | 41 | summary.json | 41.2327 | OK |
| GPTQ quant minutes | 5.33 | summary.json | 5.3295 | OK |
| AWQ quant minutes | 14.16 | summary.json | 14.1581 | OK |
| first test size (items) | 400 | original-run/results/summary.json | 400.0 | OK |
| 1,225 answers changed correctness (GPTQ) | 1225 | predictions.json (recomputed) | 1225.0 | OK |
| AWQ-HQQ delta | 1.45 | verification/awq_vs_hqq.json | 1.4526 | OK |
| AWQ-HQQ CI low | 0.65 | awq_vs_hqq.json | 0.6546 | OK |
| AWQ-HQQ CI high | 2.42 | awq_vs_hqq.json | 2.4188 | OK |
| noise null GPTQ lowest-gap flips % (mean) | 25.1 | noise-null-control/results/summary.json | 25.1007 | OK |
| noise null GPTQ net change pp (mean) | -1.58 | noise-null-control/results/summary.json | -1.5778 | OK |
| noise null AWQ lowest-gap flips % (mean) | 24.1 | noise-null-control/results/summary.json | 24.1373 | OK |
| noise null AWQ net change pp (mean) | -1.35 | noise-null-control/results/summary.json | -1.3538 | OK |
| noise null HQQ lowest-gap flips % (mean) | 27.5 | noise-null-control/results/summary.json | 27.4829 | OK |
| noise null HQQ net change pp (mean) | -2.35 | noise-null-control/results/summary.json | -2.3491 | OK |
| observed GPTQ highest-gap flips % | 0.13 | noise-null summary (observed) | 0.1315 | OK |
| observed AWQ highest-gap flips % | 0.05 | noise-null summary (observed) | 0.0526 | OK |
| observed HQQ highest-gap flips % | 0.13 | noise-null summary (observed) | 0.1315 | OK |
| secondary noise high-gap flips min % (post: 0.5) | 0.5 | noise-null summary | 0.5096 | OK |
| secondary noise high-gap flips max % (post: 2) | 2.0 | noise-null summary | 2.0683 | OK |
| noise lowest-gap within ~1 point of observed (max abs diff pp) | 1.0 | noise-null summary | 0.6002 | OK |
| noise repetitions | 500 | noise-null summary | 500.0 | OK |

## Fixes made to the article this pass

| item | before | after |
|---|---|---|
| Quantized artifact size | "roughly 5.7 GiB" (HQQ is 5.77) | "5.7–5.8 GiB" (FIXED) |
| AWQ retained-subset interval [−0.99, −0.49] | described as a "narrow crossing" of the margin; it sits entirely above −1 | stated correctly, with the selection caveat (FIXED) |
| "GPTQ and AWQ preserve more accuracy than HQQ" | AWQ-versus-HQQ had never been computed | computed: +1.45 [0.65, 2.42] (FIXED) |
| "Why it happens" / "fits the decision-boundary explanation" | causal wording from correlational data | renamed "Where the flips happen"; noise control shows the concentration is not specific to quantization (FIXED) |
| Title | "Qwen3" | "Qwen3-8B" (FIXED) |

Not independently re-derivable here: the batch-check values come from saved GPU-run logs; sizes, timings and peak memory are read from saved `summary.json`, not re-measured. Cluster and exclusion bootstrap intervals are reproduced by re-running the saved scripts (same seed), not by an independent implementation.
