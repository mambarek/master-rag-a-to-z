# Exercise 4.3

In the video the dense search gets 90 percent of the weight and BM25 10 percent. Where does this number come from,
and how sensitive is it?

1. Measure the weighted hybrid search for all weights from 0.0 to 1.0 in steps of 0.1. Print Hit@3 and MRR for
   identifier, rephrased, everyday and total. At 0.0 it is pure BM25, at 1.0 pure dense search.
2. Switch off the stop words and measure again. What happens to the everyday questions?

Tip: `weighted()` from `hybrid.py` has a parameter `weight`. You find `rank_of()` and the kinds in `compare.py`. You
switch off the stop words by replacing `bm25.STOP_WORDS` with an empty set and then creating a new `Search`.

The solution is in [solution.md](solution.md). Try it yourself first.
