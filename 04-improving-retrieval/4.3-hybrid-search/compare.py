"""Compares dense search, BM25 and two kinds of hybrid search: Hit@3 and MRR."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from hybrid import Search, ranking, rrf, weighted
from index import connect

TEST_SET = Path(__file__).with_name("test_set.jsonl")  # the same as since 3.2
K = 3
KINDS = ["identifier", "rephrased", "everyday", "total"]


def rank_of(ranked, chunks, gold):
    """Rank of the first chunk from a correct section."""
    for rank, i in enumerate(ranked, 1):
        if f"{chunks[i].source}#{chunks[i].sections[0]}" in gold:
            return rank


def main():
    from sentence_transformers import SentenceTransformer

    search = Search(connect(), SentenceTransformer("BAAI/bge-m3"))
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    questions = [q for q in questions if q["sources"]]

    scores = defaultdict(lambda: defaultdict(list))
    for q in questions:
        dense, keywords = search.dense(q["question"]), search.keywords(q["question"])
        variants = {
            "dense": ranking(dense),
            "BM25": ranking(keywords),
            "hybrid RRF": rrf(ranking(dense), ranking(keywords)),
            "hybrid weighted": weighted(dense, keywords),
        }
        for name, ranked in variants.items():
            rank = rank_of(ranked, search.chunks, set(q["sources"]))
            scores[name][q["kind"]].append((rank <= K, 1 / rank))
            scores[name]["total"].append((rank <= K, 1 / rank))

    print(f"{'Hit@3 / MRR':<17}" + "".join(f"{k:>14}" for k in KINDS))
    for name, per_kind in scores.items():
        cells = [np.array(per_kind[k]).mean(axis=0) for k in KINDS]
        print(f"{name:<17}" + "".join(f"{h:>9.2f} {m:.2f}" for h, m in cells))


if __name__ == "__main__":
    main()
