# Exercise 4.4

In the video the reranker puts the first 10 candidates of the hybrid search in a new order. Why 10?

1. Measure Hit@1, MRR and the time per question for 3, 5, 10, 20 and all 47 candidates.
2. For every number, count how often the correct section is among the candidates at all. What does this number
   tell you about the limit of the reranker?
3. Which number would you take, and why?

Tip: `rerank()` from `rerank.py` has a parameter `count`. You find `rank_of()` and the test set in `compare.py`.
Measure the time with `time.perf_counter()` as there.

The solution is in [solution.md](solution.md). Try it yourself first.
