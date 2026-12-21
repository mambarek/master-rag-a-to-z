"""Solution 4.3: How much should BM25 have a say, and what do the stop words do?"""
import json
from collections import defaultdict

import numpy as np

import bm25
from compare import KINDS, TEST_SET, K, rank_of
from hybrid import Search, weighted
from index import connect


def measure(search, questions, weight):
    scores = defaultdict(list)
    for q in questions:
        ranked = weighted(search.dense(q["question"]), search.keywords(q["question"]), weight)
        rank = rank_of(ranked, search.chunks, set(q["sources"]))
        scores[q["kind"]].append((rank <= K, 1 / rank))
        scores["total"].append((rank <= K, 1 / rank))
    return [np.array(scores[k]).mean(axis=0) for k in KINDS]


def main():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    questions = [q for q in map(json.loads, filter(str.strip, lines)) if q["sources"]]

    for stop in (True, False):
        if not stop:
            bm25.STOP_WORDS = set()  # empty the list, build BM25 again
        search = Search(connect(), model)
        print(f"\nStop words {'on' if stop else 'off'}")
        print(f"{'Dense weight':<14}" + "".join(f"{k:>14}" for k in KINDS))
        for weight in np.arange(0, 1.01, 0.1):
            cells = measure(search, questions, weight)
            print(f"{weight:<14.1f}" + "".join(f"{h:>9.2f} {m:.2f}" for h, m in cells))


if __name__ == "__main__":
    main()
