"""Searches in Qdrant: uv run python search.py "question" [--source travel.md]"""
import sys

from qdrant_client.models import FieldCondition, Filter, MatchValue

from index import COLLECTION, connect


def search(client, vector, k=3, source=None):
    """The k most similar chunks, optionally only from one file."""
    filter_ = None
    if source:
        condition = FieldCondition(key="source", match=MatchValue(value=source))
        filter_ = Filter(must=[condition])
    response = client.query_points(COLLECTION, query=vector, limit=k, query_filter=filter_)
    return response.points


def main():
    from sentence_transformers import SentenceTransformer

    question = sys.argv[1]
    source = sys.argv[sys.argv.index("--source") + 1] if "--source" in sys.argv else None

    model = SentenceTransformer("BAAI/bge-m3")
    vector = model.encode(question, normalize_embeddings=True).tolist()

    for point in search(connect(), vector, source=source):
        p = point.payload
        print(f"{point.score:.3f}  {p['source']}#{p['title']}")
        print(f"       {p['text'][:80]}…")


if __name__ == "__main__":
    main()
