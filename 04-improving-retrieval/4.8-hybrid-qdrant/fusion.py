"""Fusion of two rankings, unchanged from 4.3 (hybrid.py): RRF and weighted."""
import numpy as np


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
