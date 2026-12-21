"""Compares structure-aware chunking with fixed length: Hit@3 and MRR."""
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from document import by_length, by_structure, load_chunks
from index import connect, index_chunks

TEST_SET = Path(__file__).with_name("test_set.jsonl")  # the same as in 3.2 and 4.1
COLLECTION = "comparison"  # a collection of its own, "handbook" stays untouched
K = 3


def without_provenance(markdown, source, max_chars):
    """Like by_structure, but without the provenance line."""
    return [replace(c, provenance="") for c in by_structure(markdown, source, max_chars)]


VARIANTS = [
    ("structure", by_structure, 300),
    ("structure, no provenance", without_provenance, 300),
    ("fixed length 150", by_length, 150),
    ("fixed length 300", by_length, 300),
    ("fixed length 500", by_length, 500),
    ("fixed length 1000", by_length, 1000),
]


def rank_of(client, vector, gold):
    """At which rank is the first chunk from a correct section?"""
    count = client.count(COLLECTION).count
    points = client.query_points(COLLECTION, query=vector, limit=count).points
    for rank, point in enumerate(points, 1):
        p = point.payload
        if any(f"{p['source']}#{s}" in gold for s in p["sections"]):
            return rank
    return float("inf")


def main():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")
    client = connect()
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    questions = [q for q in questions if q["sources"]]
    question_vectors = model.encode([q["question"] for q in questions],
                                    normalize_embeddings=True)

    print(f"{'Variant':<26} {'Chunks':>6} {'Avg chars':>9} "
          f"{'Hit@3':>6} {'MRR':>5} {'everyday':>8}")
    for name, split, max_chars in VARIANTS:
        chunks = load_chunks(split, max_chars)
        index_chunks(client, model, chunks, COLLECTION)
        scores = defaultdict(list)
        for q, vector in zip(questions, question_vectors):
            rank = rank_of(client, vector.tolist(), set(q["sources"]))
            scores["total"].append((rank <= K, 1 / rank))
            scores[q["kind"]].append((rank <= K, 1 / rank))
        total, everyday = np.array(scores["total"]), np.array(scores["everyday"])
        length = np.mean([len(c.text) for c in chunks])
        print(f"{name:<26} {len(chunks):>6} {length:>9.0f} {total[:, 0].mean():>6.2f} "
              f"{total[:, 1].mean():>5.2f} {everyday[:, 0].mean():>8.2f}")


if __name__ == "__main__":
    main()
