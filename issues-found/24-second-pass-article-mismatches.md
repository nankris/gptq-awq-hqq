# Second-pass article mismatches and overreach

**What:** A full number audit (177 quoted values) found no numerical errors beyond rounding, but four wording or coverage problems in the article text.
**Evidence:** `verification/number_audit_2026-10-26.md`. (1) Quantized sizes were quoted as "roughly 5.7 GiB"; HQQ is 5.77 GiB. (2) AWQ's retained-subset interval [-0.99, -0.49] was called a narrow crossing of the margin; it lies entirely above -1. (3) "GPTQ and AWQ preserve more accuracy than HQQ" had no direct AWQ-versus-HQQ comparison; computed in `verification/awq_vs_hqq.json` (+1.45 [0.65, 2.42]). (4) The decision-boundary explanation of the flip concentration was unhedged.
**Impact:** Text-only; no table or figure value changed.
**Status:** Fixed in the article.
