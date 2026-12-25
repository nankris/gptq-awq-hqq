# Accuracy loss and decision stability

Retrospective CPU analyses of the full-test Qwen3-8B predictions. The frozen hypotheses, sample sizes and decision rules are in [PLAN.md](../PLAN.md). No model is loaded and no original result is modified.

Run from the repository root with two numerical threads:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python decision-stability/analyze.py --draws 20000 --output decision-stability/results
```

`items.csv` retains aligned per-item derived outcomes; `subjects.csv` retains subject aggregates; `bootstrap.npz` retains every bootstrap draw; `summary.json` contains publication numbers; `provenance.json` hashes inputs and records runtime. The pilot uses `--draws 200 --output decision-stability/pilot`. Intervals describe resampling assumptions, not repeated quantization runs. Cluster resampling treats MMLU subjects as exchangeable and ARC questions as independent. Marginal intervals are not corrected for multiple comparisons.
