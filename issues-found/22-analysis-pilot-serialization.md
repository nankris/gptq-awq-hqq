# Pilot JSON serialization failure

The first 200-draw CPU pilot computed outputs but could not serialize a NumPy boolean in the concentration decision. Its partial `decision-stability/pilot/` files are retained and must not be used as publication results. An explicit Python bool conversion fixed serialization without changing calculations or decision rules. The successful `pilot-complete/` took 0.86 seconds and about 109 MiB peak RSS; the full 20,000-draw analysis used `results/`. Neither the partial pilot nor the successful pilot supplied publication numbers.

The first table-rendering pass also rejected integer cells in the churn table. Converting cells to strings fixed the renderer call; the CSV and numerical results were unchanged. The missing table was rendered from the saved CSV and visually inspected alongside the other figures.
