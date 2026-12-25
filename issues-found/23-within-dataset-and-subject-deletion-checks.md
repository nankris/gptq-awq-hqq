# Within-dataset ranking and subject deletion

**What:** The pooled gap quartiles mix MMLU and ARC, and the pooled loss could be driven by a few MMLU subjects.
**Evidence:** `dataset-controls/results/summary.json`. Within each dataset the lowest-gap quarter's Wilson interval lies above the highest-gap quarter's for all three recipes. Deleting any one of 57 subjects leaves HQQ between -2.54 and -1.81 pp; GPTQ between -1.05 and -0.73.
**Impact:** Strengthens the churn explanation and HQQ verdict. ARC's net loss is concentrated in its closest quarter (retained-set loss about 0), based on 293 items per quarter, so wide intervals. GPTQ/AWQ remain unresolved against the one-point margin.
**Status:** Added to the article. The first full run failed at JSON serialization (NumPy bool); the failed folder is kept as `dataset-controls/failed-serialization-run/`, fixed with explicit `bool()` and rerun with identical calculations. Still open: scorer validation, calibration-seed variation, other model families.
