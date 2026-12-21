# Solution 4.3

Code: [solution.py](solution.py). Qdrant has to be running and `index.py` has to have run once. The run takes
about a minute:

```bash
uv run python solution.py
```

Result with bge-m3 and Qdrant 1.20.3 (measured on 21 December 2026), Hit@3 / MRR:

| Dense weight | identifier | rephrased | everyday | total |
|---|---|---|---|---|
| 0.0 (BM25 only) | 1.00 / 1.00 | 0.88 / 0.81 | 0.44 / 0.47 | 0.83 / 0.82 |
| 0.5 | 1.00 / 1.00 | 1.00 / 0.89 | 0.78 / 0.63 | 0.94 / 0.88 |
| 0.6 | 1.00 / 1.00 | 1.00 / 0.96 | 0.78 / 0.67 | 0.94 / 0.91 |
| 0.7 | 1.00 / 1.00 | 1.00 / 0.96 | 0.83 / 0.70 | 0.96 / 0.91 |
| 0.8 | 1.00 / 0.87 | 1.00 / 0.97 | 0.89 / 0.78 | 0.97 / 0.93 |
| **0.9** | **1.00 / 0.87** | **1.00 / 0.97** | **0.89 / 0.83** | **0.97 / 0.94** |
| 1.0 (dense only) | 0.80 / 0.75 | 1.00 / 0.96 | 0.89 / 0.86 | 0.96 / 0.94 |

From 0.7 to 0.9 the values are close together, so the weight is not very sensitive. 0.8 and 0.9 share the best
Hit@3; 0.9 is slightly ahead in MRR, which is why the course uses it. A little keyword is enough: it brings the
identifiers like F-24 into the first three, and too much of it pushes the everyday questions down, because their
words ("pass", "phone", "train") also appear in the wrong sections.

Careful: we chose the weight on the test set. The more you tune on the test set, the better the numbers look,
without the assistant getting any better at new questions. That is why the method needs few, robust settings, and
for the final choice a second test set that you don't look at beforehand.

Without stop words, BM25 on its own gets a little better at the everyday questions (0.44 to 0.50) but worse at the
rephrased ones (0.88 to 0.82). The stop words in English are short and frequent, so their IDF is low anyway, and
some of them carry meaning in a question ("off" in "two weeks off" is not on the list on purpose). At 0.9 hardly
anything changes (total 0.97 / 0.94 both times), because the dense search carries most of it. One English trap: in
lower case, "it" is the IT department, which is why `bm25.py` keeps it.
