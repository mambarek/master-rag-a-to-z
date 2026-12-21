"""Solution 4.5: weights 0.5 to 1.0 as runs of their own, each compared against 0.9."""
import numpy as np

from compare import bootstrap
from experiment import log, measure
from hybrid import Search
from index import connect

WEIGHTS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def main():
    from sentence_transformers import SentenceTransformer

    search = Search(connect(), SentenceTransformer("BAAI/bge-m3"))
    runs = {}
    for w in WEIGHTS:
        ranks = measure(search, None, w, 0)
        runs[w] = log(f"weight-{w}", {"weight": w, "candidates": 0}, ranks)

    base = np.array(runs[0.9]["ranks"])
    print(f"{'Weight':<8}{'Hit@1':>7}{'MRR':>7}"
          "  against 0.9: better/worse  95 % range")
    for w, run in runs.items():
        new = np.array(run["ranks"])
        low, high = bootstrap(base, new)
        print(f"{w:<8}{run['hit1']:>7.2f}{run['mrr']:>7.2f}"
              f"  {(new < base).sum():>13} / {(new > base).sum():<10}"
              f"  {low:+.2f} to {high:+.2f}")


if __name__ == "__main__":
    main()
