"""Solution to exercise 4.11: a cascade. First search with BM25 without a rewrite; if the
best score is low, the search is unsure, and only then do we search again with HyDE and
the question.

The thresholds are shares of the questions: below a quarter, half, three quarters of the
best scores. They are chosen on the same questions we measure on; the result is therefore
rather too favourable. In a project you choose the threshold on other questions.

Usage (without a language model: the HyDE passages come from rewrites.jsonl):
  uv run python solution.py
"""
import dataclasses

import numpy as np

import compare as C


def cascade(without: list[list[int]], with_: list[list[int]], unsure: list[bool]):
    """Per question the ranking with rewrite where the search is unsure, else without."""
    return [w if u else o for o, w, u in zip(without, with_, unsure)]


def best_score(s) -> np.ndarray:
    """Per question the highest BM25 score without a rewrite: low means unsure."""
    return np.array([s.words(x["question"]).max() for x in s.search_texts])


def thresholds(values) -> dict[str, float]:
    """Below this threshold lie a quarter, half, three quarters of the questions."""
    return {f"{q:.0%}": float(np.quantile(values, q)) for q in (0.25, 0.5, 0.75)}


def gain_per_quarter(without, with_, values) -> list[float]:
    """Mean gain (with − without) per quarter of the questions, the most unsure first; the
    quarters lie between the thresholds from thresholds()."""
    quarter = np.digitize(values, list(thresholds(values).values()))
    d = np.asarray(with_) - np.asarray(without)
    return [float(d[quarter == q].mean()) if (quarter == q).any() else float("nan")
            for q in range(4)]


def lines(s) -> list[str]:
    without = [C.WAYS["BM25"][2](s, x) for x in s.search_texts]
    with_ = [C.WAYS["BM25 HyDE"][2](s, x) for x in s.search_texts]
    values = best_score(s)

    def measure(name, rankings):
        r = C.C10.evaluate(s.variant, rankings, s.questions, s.merge)
        return dataclasses.replace(r, name=name)

    ways = [("BM25 no rewrite", [False] * len(values))]
    ways += [(f"cascade {n}", list(values < x)) for n, x in thresholds(values).items()]
    ways += [("HyDE always", [True] * len(values))]
    results = [(name, sum(u), measure(name, cascade(without, with_, u)))
               for name, u in ways]
    base, always = results[0][2], results[-1][2]

    def against(old, new):
        if old is new:
            return ""
        c = C.C10.compare(old, new, "MRR")
        return f"{C.difference_text(c.difference)} {c.word}"

    out = [f"{'Way':<18}{'Calls':>6}{'MRR':>6}  {'vs no rewrite':<23}{'vs always'}"]
    for name, calls, r in results:
        out.append(f"{name:<18}{calls:>6}{C.per_question(r, 'MRR').mean():>6.2f}  "
                   f"{against(base, r):<23}{against(always, r)}".rstrip())
    gain = gain_per_quarter(C.per_question(base, "MRR"), C.per_question(always, "MRR"),
                            values)
    out.append("MRR gain from HyDE per quarter, most unsure first: "
               + " ".join(f"{g:+.2f}" for g in gain))
    return out


if __name__ == "__main__":
    print("\n".join(lines(C.Search())))
