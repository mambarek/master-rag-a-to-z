"""Solution 4.1: How good would the search be if we already knew the right file?"""
import json
from collections import defaultdict

from qdrant_client.models import FieldCondition, Filter, MatchValue

from index import COLLECTION, connect
from measure import TEST_SET, hit, mrr


def ranking(client, vector, source=None):
    """As in measure.py, but optionally only chunks from one file."""
    filter_ = None
    if source:
        condition = FieldCondition(key="source", match=MatchValue(value=source))
        filter_ = Filter(must=[condition])
    count = client.count(COLLECTION).count
    points = client.query_points(COLLECTION, query=vector, limit=count, query_filter=filter_)
    result = []
    for point in points.points:
        section_id = f"{point.payload['source']}#{point.payload['title']}"
        if section_id not in result:
            result.append(section_id)
    return result


def main():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")
    client = connect()
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    questions = [q for q in questions if q["sources"]]

    scores = defaultdict(list)
    for q in questions:
        vector = model.encode(q["question"], normalize_embeddings=True).tolist()
        gold = set(q["sources"])
        file = q["sources"][0].split("#")[0]  # the file of the first correct source
        for name, source in [("without", None), ("with", file)]:
            ranked = ranking(client, vector, source)
            scores[q["kind"], name].append((hit(ranked, gold), mrr(ranked, gold)))
            scores["total", name].append((hit(ranked, gold), mrr(ranked, gold)))

    print(f"{'Kind':<13} {'Hit@3 without':>14} {'with':>6} {'MRR without':>12} {'with':>6}")
    for kind in ["direct", "rephrased", "identifier", "multiple", "everyday", "total"]:
        without, with_ = scores[kind, "without"], scores[kind, "with"]
        h0, m0 = (sum(s[i] for s in without) / len(without) for i in (0, 1))
        h1, m1 = (sum(s[i] for s in with_) / len(with_) for i in (0, 1))
        print(f"{kind:<13} {h0:>14.2f} {h1:>6.2f} {m0:>12.2f} {m1:>6.2f}")


if __name__ == "__main__":
    main()
