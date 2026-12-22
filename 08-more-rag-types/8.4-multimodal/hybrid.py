"""Hybrid search as in 5.3. New in 6.2: the IDs come from the content, as in Qdrant.
New in 8.4: chunks and collection can be passed in, for the texts from the images."""
import numpy as np
from qdrant_client.models import FieldCondition, Filter, MatchAny

from bm25 import BM25
from document import load_chunks
from index import COLLECTION, embedding_text, point_id


def only(allowed):
    """Qdrant filter: only points whose field access is in the list allowed."""
    return Filter(must=[FieldCondition(key="access", match=MatchAny(any=allowed))])


class Search:
    def __init__(self, client, model, allowed=None, chunks=None, collection=COLLECTION):
        """allowed: permitted values for access, for example ["everyone"].
        None means without a filter, as in 5.1. Without chunks: the handbook from load_chunks()."""
        self.client, self.model, self.allowed = client, model, allowed
        self.collection = collection
        chunks = load_chunks() if chunks is None else chunks
        self.chunks = [c for c in chunks if allowed is None or c.access in allowed]
        self.ids = [point_id(c) for c in self.chunks]  # the same IDs as in Qdrant
        self.bm25 = BM25([embedding_text(c) for c in self.chunks])

    def dense(self, question):
        """Cosine similarity from Qdrant, one value per allowed chunk."""
        vector = self.model.encode(question, normalize_embeddings=True).tolist()
        filter_ = None if self.allowed is None else only(self.allowed)
        points = self.client.query_points(self.collection, query=vector,
                                          query_filter=filter_, limit=len(self.chunks)).points
        if not points:
            raise RuntimeError("Qdrant returns nothing: run index.py")
        position = {id_: n for n, id_ in enumerate(self.ids)}
        scores = np.zeros(len(self.chunks))
        for p in points:
            scores[position[p.id]] = p.score  # a forbidden hit would be a KeyError here
        return scores

    def keywords(self, question):
        return self.bm25.scores(question)


def ranking(scores):
    """Chunk numbers, best first."""
    return list(np.argsort(-scores))


def rrf(*rankings, k=60):
    """Reciprocal Rank Fusion: only the ranks count, not the scores."""
    total = np.zeros(len(rankings[0]))
    for ranked in rankings:
        for rank, i in enumerate(ranked, 1):
            total[i] += 1 / (k + rank)
    return ranking(total)


def rescale(scores):
    """Bring to 0 to 1, so that both scores are comparable."""
    span = scores.max() - scores.min()
    return (scores - scores.min()) / span if span else np.zeros_like(scores)


def weighted(dense, keywords, weight=0.9):
    """90 percent meaning, 10 percent keyword."""
    return ranking(weight * rescale(dense) + (1 - weight) * rescale(keywords))
