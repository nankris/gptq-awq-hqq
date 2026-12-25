# Weighting, churn and runtime memory need separate claims

## Evidence and impact
The earlier small test used an equal dataset mix; the full test weights MMLU at 14,042/15,214. A narrative attributing all headline changes to sample size confounds weighting with precision. New equal-weight losses are saved in `decision-stability/results/summary.json`.

Correctness discordance excludes wrong-to-wrong answer changes. GPTQ has 8.05% correctness flips but 11.06% answer changes. Calling the former all answer flips is inaccurate.

Saved disk size is not runtime memory: `quant-noninferiority/results/summary.json` records AWQ reconstructed BF16 modules and 15.76 GiB evaluation peak despite a roughly 5.69 GiB artifact.

## Fix/status
The revised article distinguishes these quantities, adds equal-dataset sensitivity, and drops the claim that the earlier comparison changed only because of noise. Original results are preserved.
