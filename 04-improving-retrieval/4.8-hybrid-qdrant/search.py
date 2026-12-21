"""Searching handbook_hybrid: BM25 in two ways, with standard values, fusion in Qdrant.

Usage: uv run python search.py "question" way [way]
Ways: bm25 (our settings), fulltext, standard (standard values), rrf, dbsf (dense and bm25)
"""
import sys

from qdrant_client import models

from index import COLLECTION, bm25_document, connect

COUNT = 3  # hits per way on the screen


def short(provenance):
    """Only the last part of the provenance, so that the line fits on the screen."""
    return provenance.split("›")[-1].strip()


def hits(client, way, question, vector=None, collection=COLLECTION, count=COUNT,
         prefetch=47):
    """One query to Qdrant; only the fusion (dense and bm25) needs the vector."""
    if way == "fulltext":
        query = {"query": models.TextQuery(text=question), "using": "text"}
    elif way == "bm25":
        query = {"query": bm25_document(question), "using": "bm25"}
    elif way == "standard":  # without options: English, average length 256
        query = {"query": bm25_document(question, None), "using": "bm25_std"}
    else:
        kind = models.Fusion.RRF if way == "rrf" else models.Fusion.DBSF
        first = [models.Prefetch(query=vector, using="dense", limit=prefetch),
                 models.Prefetch(query=bm25_document(question), using="bm25",
                                 limit=prefetch)]
        query = {"prefetch": first, "query": models.FusionQuery(fusion=kind)}
    return client.query_points(collection, limit=count, with_payload=True, **query).points


def lines(way, points):
    """One line per hit: way (only in the first), rank, score, provenance and file."""
    result = []
    for rank, p in enumerate(points, 1):
        front = way if rank == 1 else ""
        provenance = short(p.payload["provenance"])
        line = f"{front:<10}{rank}. {p.score:>6.2f}  {provenance} ({p.payload['source']})"
        result.append(line[:86])  # at most 86 characters in the terminal
    return result


def main():
    question, *ways = sys.argv[1:]
    client = connect()
    vector = None
    if {"rrf", "dbsf"} & set(ways):
        from data import load_model

        vector = load_model().encode_query(question, normalize_embeddings=True).tolist()
    print(f"Question: {question}")
    for way in ways:
        for line in lines(way, hits(client, way, question, vector)):
            print(line)


if __name__ == "__main__":
    main()
