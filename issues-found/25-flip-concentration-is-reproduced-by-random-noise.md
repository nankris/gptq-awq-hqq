# The close-call concentration is reproduced by random score noise

**What:** Flips concentrate in the lowest BF16-gap quarter, which the article had read as supporting a decision-boundary explanation of quantization damage.
**Evidence:** `noise-null-control/results/summary.json`. Independent Gaussian noise on BF16's saved option scores, tuned to each recipe's answer-change rate, gives lowest-quarter flip rates of 25.1/24.1/27.5% against observed 24.5/24.0/27.0%. Highest-quarter flips are ~0 under noise versus 0.05-0.13% observed. At equal churn noise loses more than GPTQ (-1.58 vs -0.90) and AWQ (-1.35 vs -0.97), about the same as HQQ (-2.35 vs -2.43). A second noise shape (sd proportional to each item's score spread) misses the observed pattern in several statistics, so the comparison depends on the noise model.
**Impact:** The concentration is not evidence about the quantizer; the article now says so. The net-loss comparison is a lead only.
**Status:** Added to the article with that limit. Open: structured noise models, other checkpoints.
