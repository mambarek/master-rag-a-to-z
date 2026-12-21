"""Measuring as in 4.5, dense search only: ranks, metrics, verdict."""
import numpy as np

from data import key

HEADER = f"{'Search':<18}{'Hit@1':>6}{'MRR':>6}{'missing':>8}{'same':>8}  Verdict on Hit@1"


def exact(data, k=None):
    """By hand as in 2.2: dot product with every chunk, the most similar first."""
    scores = data.question_vectors @ data.vectors.T  # row: question, column: chunk
    return np.argsort(-scores, axis=1)[:, :k]  # minus: descending; None: all


def ranks(lists, data):
    """Per question the rank of the first correct chunk; None if none comes."""
    result = []
    for ranked, question in zip(lists, data.questions):
        gold = set(question["sources"])
        # -1: FAISS fills up with it when it found fewer chunks than asked for
        hits = [rank for rank, i in enumerate(ranked, 1)
                if i >= 0 and key(data.chunks[i]) in gold]
        result.append(hits[0] if hits else None)
    return result


def metrics(ranks):
    """Hit@1, MRR and how often the correct chunk is missing from the ranking."""
    hit1 = sum(r == 1 for r in ranks) / len(ranks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)  # a missing chunk counts zero
    missing = sum(r is None for r in ranks)
    return hit1, mrr, missing


def bootstrap(old, new, draws=10_000):
    """As in 4.5: range of the difference in Hit@1 in 95 of 100 draws."""
    diff = (new == 1).astype(float) - (old == 1)  # per question: +1, 0 or -1
    rng = np.random.default_rng(0)
    samples = rng.integers(0, len(diff), size=(draws, len(diff)))  # with replacement
    means = diff[samples].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def verdict(old, new):
    """As in 4.5: does the difference hold, or may it be chance?"""
    low, high = bootstrap(np.array(old), np.array(new))
    if low == high == 0:
        return low, high, "no difference"
    if low > 0 or high < 0:  # the whole range on one side of zero
        return low, high, "holds"
    return low, high, "may be chance"


def row(name, new, reference=None):
    """One row; with a reference also how many ranks stay the same, and the verdict."""
    hit1, mrr, missing = metrics(new)
    text = f"{name:<18}{hit1:>6.2f}{mrr:>6.2f}{missing:>8}"
    if reference is None:
        return text
    same = sum(a == b for a, b in zip(reference, new))
    low, high, word = verdict(reference, new)
    span = "" if word == "no difference" else f"{low:+.2f} to {high:+.2f} "
    return f"{text}{same:>5}/{len(new)}  {span}{word}"
