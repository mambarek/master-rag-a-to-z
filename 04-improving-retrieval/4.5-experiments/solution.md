# Solution 4.5

Code: [solution.py](solution.py). Qdrant has to be running and `index.py` has to have run once. The run takes about
half a minute and writes six runs (`weight-0.5` to `weight-1.0`) into the log:

```bash
uv run python solution.py
```

Result with bge-m3, 69 questions (measured on 21 December 2026). "better / worse" counts the questions where the
correct section is placed higher or lower than with 0.9. The range is the 95 % interval of the difference in Hit@1
from the bootstrap.

| Weight | Hit@1 | MRR | against 0.9: better / worse | 95 % range | verdict |
|---|---|---|---|---|---|
| 0.5 | 0.83 | 0.88 | 2 / 11 | −0.17 to −0.01 | worse, holds |
| 0.6 | 0.87 | 0.91 | 2 / 8 | −0.12 to +0.01 | may be chance |
| 0.7 | 0.87 | 0.91 | 2 / 7 | −0.12 to +0.01 | may be chance |
| 0.8 | 0.88 | 0.93 | 1 / 4 | −0.07 to +0.00 | may be chance |
| **0.9** | **0.91** | **0.94** | – | – | – |
| 1.0 (dense only) | 0.91 | 0.94 | 2 / 3 | −0.04 to +0.04 | may be chance |

A lot of keyword (0.5) does measurable harm. Between 0.6 and 1.0 no difference can be shown with 69 questions,
not even between 0.9 and "dense only": both have the same Hit@1, with two questions better and three worse.

On top of that: 0.9 is exactly the weight we chose on the same test set. If you pick the best of many runs, you
often catch one that did well by chance; with new questions it then falls back a little. It gets more honest if
you choose the weight on one part of the questions and check it on questions you did not use for that. With 69
questions that is tight; with a larger test set it is the usual practice.

In 4.3 0.7 to 0.9 looked almost the same. That was Hit@3: there the correct section is almost always among the
first three for all these weights. Hit@1 is stricter and shows the differences earlier.
