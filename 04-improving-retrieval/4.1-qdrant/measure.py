"""Measures the search via Qdrant with the test set from 3.2: hit rate, MRR and nDCG."""
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from index import COLLECTION, connect

TEST_SET = Path(__file__).with_name("test_set.jsonl")  # the same as in 3.2
K = 3  # the model gets this many sections in 2.4


def ranking(client, vector):
    """Section IDs, best first; every section counts only once."""
    count = client.count(COLLECTION).count
    points = client.query_points(COLLECTION, query=vector, limit=count).points
    result = []
    for point in points:
        section_id = f"{point.payload['source']}#{point.payload['title']}"
        if section_id not in result:
            result.append(section_id)
    return result


def hit(ranked, gold, k=K):
    """1 if at least one correct source is among the first k."""
    return float(any(s in gold for s in ranked[:k]))


def mrr(ranked, gold):
    """Reciprocal rank of the first correct source: rank 1 gives 1, rank 2 gives 0.5."""
    for rank, s in enumerate(ranked, 1):
        if s in gold:
            return 1 / rank
    return 0.0


def ndcg(ranked, gold, k=K):
    """How well are all correct sources placed? 1 means: all at the very top."""
    dcg = sum(1 / math.log2(rank + 1) for rank, s in enumerate(ranked[:k], 1) if s in gold)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
    return dcg / ideal


def main():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")

    client = connect()
    start = time.time()
    file = Path(next((a for a in sys.argv[1:] if not a.startswith("-")), TEST_SET))
    questions = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    questions = [q for q in questions if q["sources"]]  # "not in the handbook" is for 3.3

    per_kind = defaultdict(list)
    for q in questions:
        vector = model.encode(q["question"], normalize_embeddings=True).tolist()
        ranked = ranking(client, vector)
        gold = set(q["sources"])
        scores = (hit(ranked, gold), mrr(ranked, gold), ndcg(ranked, gold))
        per_kind[q["kind"]].append(scores)
        per_kind["total"].append(scores)
        if "-v" in sys.argv and scores[1] < 1:
            print(f"{scores[1]:.2f}  {q['question']}")
            print(f"      expected {sorted(gold)}\n      found    {ranked[:3]}")

    print(f"\n{len(questions)} questions searched in {time.time() - start:.1f} s")
    print(f"\n{'Kind':<13} {'Questions':>9} {'Hit@' + str(K):>7} {'MRR':>6} "
          f"{'nDCG@' + str(K):>8}")
    for kind in ["direct", "rephrased", "identifier", "multiple", "everyday", "total"]:
        if not per_kind[kind]:
            continue
        s = np.array(per_kind[kind])
        print(f"{kind:<13} {len(s):>9} {s[:, 0].mean():>7.2f} "
              f"{s[:, 1].mean():>6.2f} {s[:, 2].mean():>8.2f}")


if __name__ == "__main__":
    main()
