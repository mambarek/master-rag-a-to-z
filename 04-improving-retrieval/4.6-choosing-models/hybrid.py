"""Hybrid search: merge the dense search from Qdrant with BM25."""
import numpy as np

from bm25 import BM25
from document import load_chunks
from index import COLLECTION, embedding_text


class Search:
    def __init__(self, client, model, collection=COLLECTION):
        self.client, self.model, self.collection = client, model, collection
        self.chunks = load_chunks()  # same order as in Qdrant: id = position in the list
        self.bm25 = BM25([embedding_text(c) for c in self.chunks])

    def dense(self, question):
        """Cosine similarity from Qdrant, one value per chunk."""
        # encode_query: with the instruction for questions, if the model brings one
        vector = self.model.encode_query(question, normalize_embeddings=True).tolist()
        count = len(self.chunks)
        points = self.client.query_points(self.collection, query=vector, limit=count).points
        scores = np.zeros(len(self.chunks))
        for p in points:
            scores[p.id] = p.score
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
