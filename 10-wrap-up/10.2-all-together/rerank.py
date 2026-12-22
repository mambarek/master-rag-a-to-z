"""Reranking: put the first candidates in a new order with a cross-encoder.
New in 6.7: the reranker's scores for the trace (rerank_with_scores)."""
import sys

import numpy as np

from index import embedding_text

MODEL = "BAAI/bge-reranker-v2-m3"  # cross-encoder: reads question and text together
CANDIDATES = 10
EXAMPLE = "How early do I have to say I want two weeks off?"


def score(reranker, question, candidates, chunks):
    """One number per pair of question and text: how well does the text answer it?"""
    pairs = [(question, embedding_text(chunks[i])) for i in candidates]
    return reranker.predict(pairs)


def rerank_with_scores(reranker, question, ranked, chunks, count=CANDIDATES):
    """New in 6.7: as rerank, plus the score of every candidate (index -> score)."""
    candidates = ranked[:count]
    scores = score(reranker, question, candidates, chunks)
    new = [candidates[j] for j in np.argsort(-scores)]
    values = {i: float(s) for i, s in zip(candidates, scores)}
    return new + ranked[count:], values


def rerank(reranker, question, ranked, chunks, count=CANDIDATES):
    """Sort the first candidates by the reranker, the rest stays behind them."""
    return rerank_with_scores(reranker, question, ranked, chunks, count)[0]


def main():
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from hybrid import Search, weighted
    from index import connect

    question = sys.argv[1] if len(sys.argv) > 1 else EXAMPLE
    search = Search(connect(), SentenceTransformer("BAAI/bge-m3"))
    reranker = CrossEncoder(MODEL)
    before = weighted(search.dense(question), search.keywords(question))
    after = rerank(reranker, question, before, search.chunks)
    print(f"Question: {question}")
    print(f"{'':3}{'hybrid':40}with reranker")
    for rank, (a, b) in enumerate(zip(before[:3], after[:3]), 1):
        a, b = search.chunks[a], search.chunks[b]
        print(f"{rank:<3}{a.source + '#' + a.sections[0]:40}{b.source}#{b.sections[0]}")


if __name__ == "__main__":
    main()
