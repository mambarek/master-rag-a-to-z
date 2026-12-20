# Solution 3.2

Code: [solution.py](solution.py). Run it in this folder:

```bash
uv run python solution.py
```

The solution uses `ranking` and `hit` from `measure.py` and calls `hit` once for every limit.
`np.array(...).mean(axis=0)` averages column by column, so per limit.

Result with bge-m3 (measured on 20 December 2026):

| Kind | Hit@1 | Hit@3 | Hit@5 |
|---|---|---|---|
| direct | 0.96 | 1.00 | 1.00 |
| rephrased | 0.94 | 0.94 | 1.00 |
| identifier | 0.80 | 0.80 | 1.00 |
| multiple | 1.00 | 1.00 | 1.00 |
| everyday | 0.78 | 0.83 | 0.89 |
| total | 0.90 | 0.93 | 0.97 |

Five sections instead of three gain four percentage points in total, most of all for the identifiers (F-24 is in
fifth place), for the rephrased questions ("leftover training money" finds the learning budget in fourth place) and
for the everyday questions. The price: a longer prompt, so more computing time and more text in which the model has
to find the answer. It is better to improve the search itself. We do that in section 4.
