"""Solution to exercise 4.8: k series, one setting at a time, RRF with weights, the train.

Usage (after index.py; train after forms.py index and m3_sparse.py index):
  uv run python solution.py k | settings | weights | train
"""
import sys

from qdrant_client import models

from bm25 import STOP_WORDS
from data import embedding_text, load_data, load_model
from forms import vocabulary, with_forms
from index import COLLECTION, OPTIONS, bm25_document, connect
from measure import Scores, alone, qdrant_ranking, table, with_rrf, with_weight
from search import hits, lines

SETTINGS = {  # one setting changed at a time, the rest stays as in OPTIONS
    "no stemmer": {**OPTIONS, "stemmer": {"type": "none"}},
    "no stop words": {**OPTIONS, "stopwords": {"custom": []}},
    "only avg_len 256": {**OPTIONS, "avg_len": 256},
    "stop words from 4.3": {**OPTIONS, "stopwords": {"custom": sorted(STOP_WORDS)}},
}
TRAIN = "Left my phone on the train"


def k_series(client, data, collection=COLLECTION):
    """Task 1: our rrf with different k, BM25 by hand as in 4.3."""
    s = Scores(client, data, collection)
    entries = [(f"RRF k={k}", with_rrf(s, s.by_hand, k)) for k in (1, 2, 5, 10, 30, 60)]
    return table(data, "RRF k=60", entries)


def settings(client, data, collection=COLLECTION):
    """Task 2: one setting at a time, as a sparse vector created afterwards."""
    s = Scores(client, data, collection)
    texts = [embedding_text(c) for c in data.chunks]
    entries = [("Qdrant english", alone(s.english))]
    names = []
    for number, (name, options) in enumerate(SETTINGS.items()):
        vector = f"setting_{number}"
        kind = models.SparseVectorNameConfig(
            sparse=models.SparseVectorConfig(modifier=models.Modifier.IDF))
        client.create_vector_name(collection, vector_name=vector, vector_name_config=kind)
        client.update_vectors(collection, points=[
            models.PointVectors(id=i, vector={vector: bm25_document(t, options)})
            for i, t in enumerate(texts)], wait=True)
        names.append(vector)

        def scores(question, v, vector=vector, options=options):  # same options to ask
            return s.from_qdrant(bm25_document(question, options), vector)
        entries.append((name, alone(scores)))
    try:
        return table(data, "Qdrant english", entries)
    finally:
        for vector in names:
            client.delete_vector_name(collection, vector)


def rrf_with_weights(s, weights):
    """Qdrant's RRF, the dense list counts more; ties again by number."""
    def ranked(question, vector):
        first = [models.Prefetch(query=vector.tolist(), using="dense", limit=s.count),
                 models.Prefetch(query=bm25_document(question), using="bm25",
                                 limit=s.count)]
        query = models.RrfQuery(rrf=models.Rrf(weights=weights))
        points = s.client.query_points(s.collection, prefetch=first, query=query,
                                       limit=s.count).points
        return qdrant_ranking(points, s.count)
    return ranked


def rrf_weights(client, data, collection=COLLECTION):
    """Task 3: does RRF with weights come close to the weighted fusion from 4.3?"""
    s = Scores(client, data, collection)
    entries = [("weighted 0.9 (4.3)", with_weight(s, s.by_hand)),
               ("Qdrant RRF (k=2)", s.in_qdrant("rrf")),
               ("RRF weights 0.9/0.1", rrf_with_weights(s, [0.9, 0.1])),
               ("RRF weights 9/1", rrf_with_weights(s, [9.0, 1.0]))]
    return table(data, "weighted 0.9 (4.3)", entries)


def train(client, m3, collection=COLLECTION):
    """Task 4: two hits each with BM25, with word forms and with bge-m3 sparse."""
    from document import load_chunks
    from m3_sparse import search

    v = vocabulary([embedding_text(c) for c in load_chunks()])
    forms = client.query_points(collection, query=bm25_document(with_forms(TRAIN, v)),
                                using="bm25_forms", limit=2, with_payload=True).points
    result = [f"Question: {TRAIN}"]
    result += lines("bm25", hits(client, "bm25", TRAIN, collection=collection, count=2))
    result += lines("+ forms", forms)
    result += lines("m3", search(client, m3, TRAIN, collection, count=2))
    return result


def main():
    command = (sys.argv[1:] or ["k"])[0]
    client = connect()
    if command == "train":
        from m3_sparse import M3

        output = train(client, M3())
    else:
        function = {"k": k_series, "settings": settings, "weights": rrf_weights}[command]
        output = function(client, load_data(load_model()))
    for text in output:
        print(text)


if __name__ == "__main__":
    main()
