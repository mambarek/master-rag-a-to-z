"""Measuring as in 4.5, for keyword search and fusion: Hit@1, Hit@3, MRR and verdict.

Usage (after index.py): uv run python measure.py bm25 [--reference english] | k | fusion
forms needs forms.py index first, m3 needs m3_sparse.py index first.
"""
import sys

import numpy as np
from qdrant_client import models

from bm25 import BM25
from data import embedding_text, key, load_data, load_model
from forms import vocabulary, with_forms
from fusion import ranking, rrf, weighted
from index import COLLECTION, bm25_document, connect
from search import hits

NARROW = 0.005  # a limit this close to zero: the verdict hangs in the balance
ABOVE = "the row above"  # reference when pairs stand one below the other


def rank(ranked, chunks, gold):
    """Rank of the first chunk from a correct section; None if none comes."""
    for r, i in enumerate(ranked, 1):
        if key(chunks[i]) in gold:
            return r
    return None


def per_question(ranks, metric):
    """One number per question: hit yes (1) or no (0), for MRR 1 divided by the rank."""
    if metric == "MRR":
        return np.array([1 / r if r else 0.0 for r in ranks])
    limit = {"Hit@1": 1, "Hit@3": 3}[metric]
    return np.array([1.0 if r and r <= limit else 0.0 for r in ranks])


def metrics(ranks):
    """Hit@1, Hit@3 and MRR over all questions."""
    return tuple(per_question(ranks, m).mean() for m in ("Hit@1", "Hit@3", "MRR"))


def bootstrap(old, new, metric, draws=10_000):
    """As in 4.5: range of the difference in 95 of 100 draws, now for every metric."""
    diff = per_question(new, metric) - per_question(old, metric)  # per question
    rng = np.random.default_rng(0)
    samples = rng.integers(0, len(diff), size=(draws, len(diff)))  # with replacement
    return np.percentile(diff[samples].mean(axis=1), [2.5, 97.5])


def judge(low, high):
    """The word for the range: no difference, holds (perhaps narrowly) or chance."""
    if low == high == 0:
        return "no difference"
    if low > 0 or high < 0:  # the whole range on one side of zero
        return "holds, narrowly" if min(abs(low), abs(high)) < NARROW else "holds"
    return "may be chance"


def verdict(old, new, metric):
    return judge(*bootstrap(old, new, metric))


def qdrant_ranking(points, count):
    """Qdrant's result as a ranking. With equal scores Qdrant sets no order; we then
    take the smaller number first. Missing chunks go to the end."""
    ordered = [p.id for p in sorted(points, key=lambda p: (-p.score, p.id))]
    return ordered + [i for i in range(count) if i not in ordered]


def header(reference):
    return f"{'':<22}{'Hit@1':>6}{'Hit@3':>6}{'MRR':>6}  Verdict Hit@3, MRR vs {reference}"


def row(name, ranks, reference=None):
    """One row of the table; with a reference also the verdicts for Hit@3 and MRR."""
    hit1, hit3, mrr = metrics(ranks)
    text = f"{name:<22}{hit1:>6.2f}{hit3:>6.2f}{mrr:>6.2f}"
    if reference is None:
        return text
    hit3, mrr = verdict(reference, ranks, "Hit@3"), verdict(reference, ranks, "MRR")
    return f"{text}  {hit3:<18}{mrr}"


class Scores:
    """Per question the scores of all chunks, in every way; without a hit the score is 0."""

    def __init__(self, client, data, collection=COLLECTION, m3=None):
        self.client, self.collection, self.m3 = client, collection, m3
        self.count = len(data.chunks)
        texts = [embedding_text(c) for c in data.chunks]
        self.hand = BM25(texts)  # our BM25 from 4.3
        self.vocabulary = vocabulary(texts)
        self.hand_forms = BM25([with_forms(t, self.vocabulary) for t in texts])

    def from_qdrant(self, query, using):
        values = np.zeros(self.count)
        points = self.client.query_points(self.collection, query=query, using=using,
                                          limit=self.count).points
        for p in points:
            values[p.id] = p.score
        return values

    def dense(self, question, vector):
        return self.from_qdrant(vector.tolist(), "dense")

    def by_hand(self, question, vector):
        return self.hand.scores(question)

    def english(self, question, vector):
        return self.from_qdrant(bm25_document(question), "bm25")

    def standard(self, question, vector):
        return self.from_qdrant(bm25_document(question, None), "bm25_std")

    def fulltext(self, question, vector):
        return self.from_qdrant(models.TextQuery(text=question), "text")

    def hand_with_forms(self, question, vector):
        return self.hand_forms.scores(with_forms(question, self.vocabulary))

    def english_with_forms(self, question, vector):
        text = with_forms(question, self.vocabulary)
        return self.from_qdrant(bm25_document(text), "bm25_forms")

    def bge_m3(self, question, vector):
        from m3_sparse import as_vector

        return self.from_qdrant(as_vector(self.m3.weights(question)), "m3")

    def in_qdrant(self, kind):
        """Qdrant's own fusion (rrf or dbsf) as a ranking, ties by number."""
        def ranked(question, vector):
            points = hits(self.client, kind, question, vector.tolist(), self.collection,
                          count=self.count, prefetch=self.count)
            return qdrant_ranking(points, self.count)
        return ranked


def alone(scores):
    """Ranking from one way alone."""
    return lambda question, vector: ranking(scores(question, vector))


def with_rrf(s, keywords, k):
    return lambda question, vector: rrf(ranking(s.dense(question, vector)),
                                        ranking(keywords(question, vector)), k=k)


def with_weight(s, keywords):
    return lambda question, vector: weighted(s.dense(question, vector),
                                             keywords(question, vector))


def tables(s):
    """Per command: the reference for the header and the rows (name, ranking)."""
    return {
        "bm25": ("BM25 by hand", [
            ("BM25 by hand", alone(s.by_hand)), ("Qdrant english", alone(s.english)),
            ("full-text english", alone(s.fulltext)),
            ("standard values", alone(s.standard))]),
        "k": ("RRF k=60 (4.3)", [
            ("dense", alone(s.dense)), ("RRF k=60 (4.3)", with_rrf(s, s.by_hand, 60)),
            ("RRF k=10", with_rrf(s, s.by_hand, 10)),
            ("RRF k=1", with_rrf(s, s.by_hand, 1)),
            ("RRF k=1, Qdrant BM25", with_rrf(s, s.english, 1)),
            ("Qdrant RRF (k=2)", s.in_qdrant("rrf"))]),
        "fusion": ("weighted 0.9 (4.3)", [
            ("weighted 0.9 (4.3)", with_weight(s, s.by_hand)), ("dense", alone(s.dense)),
            ("RRF k=1", with_rrf(s, s.by_hand, 1)),
            ("Qdrant RRF (k=2)", s.in_qdrant("rrf")),
            ("Qdrant DBSF", s.in_qdrant("dbsf"))]),
        "forms": (ABOVE, [
            ("BM25 by hand", alone(s.by_hand)),
            ("  + word forms", alone(s.hand_with_forms)),
            ("Qdrant english", alone(s.english)),
            ("  + word forms", alone(s.english_with_forms)),
            ("weighted 0.9 (4.3)", with_weight(s, s.by_hand)),
            ("  + word forms", with_weight(s, s.hand_with_forms))]),
        "m3": (ABOVE, [
            ("BM25 by hand", alone(s.by_hand)), ("  bge-m3 sparse", alone(s.bge_m3)),
            ("weighted 0.9 (4.3)", with_weight(s, s.by_hand)),
            ("  with bge-m3", with_weight(s, s.bge_m3)),
            ("RRF k=1", with_rrf(s, s.by_hand, 1)),
            ("  with bge-m3", with_rrf(s, s.bge_m3, 1))]),
    }


def table(data, reference, entries):
    """All questions on all rows; the verdict against the reference or the row above."""
    ranks = []
    for _, ranking_of in entries:
        ranks.append([rank(ranking_of(q["question"], v), data.chunks, set(q["sources"]))
                      for q, v in zip(data.questions, data.question_vectors)])
    names = [name for name, _ in entries]
    result = [header(reference)]
    for number, name in enumerate(names):
        if reference == ABOVE:
            against = ranks[number - 1] if name.startswith("  ") else None
        else:
            against = None if name == reference else ranks[names.index(reference)]
        result.append(row(name, ranks[number], against))
    return result


def measure(client, data, command, collection=COLLECTION, reference=None, m3=None):
    """One command: all questions on all rows; returns the text for the terminal."""
    default, entries = tables(Scores(client, data, collection, m3))[command]
    return table(data, reference or default, entries)


def main():
    command, *rest = sys.argv[1:] or ["bm25"]
    reference = None
    if rest[:1] == ["--reference"]:
        reference = {"english": "Qdrant english"}.get(rest[1])
    model = load_model()
    m3 = None
    if command == "m3":
        from m3_sparse import M3

        m3 = M3(model)
    for text in measure(connect(), load_data(model), command, reference=reference, m3=m3):
        print(text)


if __name__ == "__main__":
    main()
