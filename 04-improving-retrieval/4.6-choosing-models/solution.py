"""Solution 4.6, task 1: weights 0.5 to 1.0 for Qwen3, each against dense only."""
import time

import numpy as np

from compare import verdict
from experiment import log, measure
from hybrid import Search
from index import connect
from models import collection, load_embedding

WEIGHTS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def header():
    return (f"{'Weight':<8}{'Hit@1':>6}{'MRR':>7}"
            "  against dense only: better / worse  Verdict")


def row(weight, run, base):
    old, new = np.array(base), np.array(run["ranks"])
    text = verdict(old, new)[2]
    return (f"{weight:<8}{run['hit1']:>6.2f}{run['mrr']:>7.2f}"
            f"  {(new < old).sum():>26} / {(new > old).sum():<5}  {text}")


def main():
    search = Search(connect(), load_embedding("qwen3-0.6b"), collection("qwen3-0.6b"))
    measure(search, None, 1.0, 0, count=1)  # warm up, does not count
    runs = {}
    for w in WEIGHTS:
        start = time.perf_counter()
        ranks = measure(search, None, w, 0)
        ms = (time.perf_counter() - start) * 1000 / len(ranks)
        chosen = {"model": "qwen3-0.6b", "weight": w, "candidates": 0, "reranker": None}
        runs[w] = log(f"qwen3-weight-{w}", chosen, ranks, ms)

    print(header())
    for w, run in runs.items():
        print(row(w, run, runs[1.0]["ranks"]))


if __name__ == "__main__":
    main()
