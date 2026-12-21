# Solution 4.1

Code: [solution.py](solution.py). Qdrant has to be running and `index.py` has to have run once. Run it in this
folder:

```bash
uv run python solution.py
```

Result with bge-m3 and Qdrant 1.20.3 (measured on 21 December 2026):

| Kind | Hit@3 without | with | MRR without | with |
|---|---|---|---|---|
| direct | 1.00 | 1.00 | 0.98 | 1.00 |
| rephrased | 0.94 | 1.00 | 0.96 | 0.97 |
| identifier | 0.80 | 1.00 | 0.84 | 1.00 |
| multiple | 1.00 | 1.00 | 1.00 | 1.00 |
| everyday | 0.83 | 0.89 | 0.82 | 0.88 |
| total | 0.93 | 0.97 | 0.92 | 0.96 |

The identifiers gain the most: with the filter, the question about form F-24 finds `work.md#Working from Abroad`,
because only a few chunks are left in `work.md`. The everyday questions gain too, from 0.83 to 0.89.

This is an upper limit, not a real result: we told the filter the right file. In a real assistant someone would
have to choose it first, for example a drop-down menu or the model itself. We will need filters on the payload
again in 5.2, there for permissions: who may see which sections?
