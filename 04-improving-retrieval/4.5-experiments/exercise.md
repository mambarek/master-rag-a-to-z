# Exercise 4.5

In 4.3 we set the weight of the hybrid search to 0.9, chosen on the test set. Is 0.9 really better than its
neighbours?

1. Run one experiment with `experiment.py` for each of the weights 0.5, 0.6, 0.7, 0.8 and 1.0, each with a name of
   its own. You already have the run with 0.9 from the video (`hybrid`).
2. Look at all runs with `overview.py`.
3. Compare every run against `hybrid` with `compare.py`. Which differences hold, which may be chance?
4. What does that mean for the choice of the weight?

Tip: `uv run python experiment.py weight-0.6 --weight 0.6` creates a run. If you prefer writing Python: the
functions `measure()` and `log()` from `experiment.py` and `bootstrap()` from `compare.py` also work in a loop of
your own.

The solution is in [solution.md](solution.md). Try it yourself first.
