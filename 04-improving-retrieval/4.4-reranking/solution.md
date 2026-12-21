# Solution 4.4

Code: [solution.py](solution.py). Qdrant has to be running and `index.py` has to have run once. The run takes
about a minute:

```bash
uv run python solution.py
```

Result with bge-m3 and bge-reranker-v2-m3 on an Apple M1 Max (measured on 21 December 2026). "included" means: the
correct section is among the candidates of the hybrid search.

| Candidates | included | Hit@1 | MRR | everyday Hit@1 | ms per question |
|---|---|---|---|---|---|
| 3 | 0.97 | 0.96 | 0.97 | 0.89 | 38 |
| 5 | 0.97 | 0.96 | 0.97 | 0.89 | 51 |
| **10** | **0.99** | **0.93** | **0.95** | **0.78** | **91** |
| 20 | 1.00 | 0.93 | 0.95 | 0.78 | 161 |
| 47 (all) | 1.00 | 0.93 | 0.95 | 0.78 | 358 |

The reranker can only reorder what the first search delivered. With 3 or 5 candidates the correct section is
missing twice, and then even the best reranker can't help ("Can I put WhatsApp on my work laptop?" is in ninth
place). From 10 on it is almost always included.

But here more candidates also mean more chances to be fooled. With 10, two everyday questions end up in second
place, where 3 or 5 candidates put them first: for "Left my phone on the train" the reranker puts
`hr.md#Written Warnings` on top, for "I've lost my pass for the door, what now?" `it.md#Passwords`. Both come from
places 4 to 10, which the reranker never sees with 3 or 5 candidates.
The time grows almost evenly with the number, because the cross-encoder reads every pair on its own.

So on our test set 3 or 5 would be best. We still take 10: the gain of 3 is two questions, measured on the same
test set we choose with (see solution 4.3), and with larger document collections the correct section is less often
this far up; there 20 to 50 candidates are common. Measure it with your own test set. And look at the cases where
the reranker gets worse: a cross-encoder is strong, but not infallible.
