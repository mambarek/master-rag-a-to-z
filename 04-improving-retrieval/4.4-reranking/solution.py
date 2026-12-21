"""Solution 4.4: How many candidates should the reranker put in a new order?"""
import json
import time
from collections import defaultdict

import numpy as np

from compare import TEST_SET, rank_of
from hybrid import Search, weighted
from index import connect
from rerank import MODEL, rerank

COUNTS = [3, 5, 10, 20, None]  # None = all chunks


def main():
    from sentence_transformers import CrossEncoder, SentenceTransformer

    search = Search(connect(), SentenceTransformer("BAAI/bge-m3"))
    reranker = CrossEncoder(MODEL)
    counts = [n or len(search.chunks) for n in COUNTS]
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    questions = [q for q in questions if q["sources"]]

    scores, times = defaultdict(list), defaultdict(list)
    for q in questions:
        question, gold = q["question"], set(q["sources"])
        hybrid = weighted(search.dense(question), search.keywords(question))
        before = rank_of(hybrid, search.chunks, gold)
        for n in counts:
            start = time.perf_counter()
            new = rerank(reranker, question, hybrid, search.chunks, count=n)
            times[n].append(time.perf_counter() - start)
            rank = rank_of(new, search.chunks, gold)
            # included: was the correct section among the n candidates at all?
            scores[n].append((before <= n, rank == 1, 1 / rank))

    everyday = np.array([q["kind"] == "everyday" for q in questions])
    print(f"{'Candidates':>10}{'included':>10}{'Hit@1':>7}{'MRR':>6}"
          f"{'everyday Hit@1':>16}{'ms':>6}")
    for n in counts:
        s = np.array(scores[n])  # columns: included, Hit@1, 1/rank
        included, h1, mrr = s.mean(axis=0)
        ms = np.mean(times[n]) * 1000
        print(f"{n:>10}{included:>10.2f}{h1:>7.2f}{mrr:>6.2f}"
              f"{s[everyday, 1].mean():>16.2f}{ms:>6.0f}")


if __name__ == "__main__":
    main()
