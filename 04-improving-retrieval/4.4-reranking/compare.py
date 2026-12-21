"""Compares the search with and without a reranker: Hit@1, MRR and time per question."""
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from hybrid import Search, ranking, weighted
from index import connect
from rerank import MODEL, rerank

TEST_SET = Path(__file__).with_name("test_set.jsonl")  # the same as since 3.2
KINDS = ["identifier", "rephrased", "everyday", "total"]


def rank_of(ranked, chunks, gold):
    """Rank of the first chunk from a correct section."""
    for rank, i in enumerate(ranked, 1):
        if f"{chunks[i].source}#{chunks[i].sections[0]}" in gold:
            return rank


def main():
    from sentence_transformers import CrossEncoder, SentenceTransformer

    search = Search(connect(), SentenceTransformer("BAAI/bge-m3"))
    reranker = CrossEncoder(MODEL)
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    questions = [q for q in questions if q["sources"]]

    scores, times = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for q in questions:
        question, chunks = q["question"], search.chunks
        dense = search.dense(question)
        hybrid = weighted(dense, search.keywords(question))
        variants = {"dense": ranking(dense), "hybrid": hybrid}
        for name in ["dense", "hybrid"]:
            start = time.perf_counter()
            new = rerank(reranker, question, variants[name], chunks)
            times[f"{name} + reranker"].append(time.perf_counter() - start)
            variants[f"{name} + reranker"] = new
        for name, ranked in variants.items():
            rank = rank_of(ranked, chunks, set(q["sources"]))
            for kind in (q["kind"], "total"):
                scores[name][kind].append((rank == 1, 1 / rank))

    head = "".join(f"{k:>14}" for k in KINDS)
    print(f"{'Hit@1 / MRR':<18}{head}   ms per question")
    for name in ["dense", "hybrid", "dense + reranker", "hybrid + reranker"]:
        cells = [np.array(scores[name][k]).mean(axis=0) for k in KINDS]
        ms = f"{np.mean(times[name]) * 1000:8.0f}" if times[name] else ""
        print(f"{name:<18}" + "".join(f"{h:>9.2f} {m:.2f}" for h, m in cells) + ms)


if __name__ == "__main__":
    main()
