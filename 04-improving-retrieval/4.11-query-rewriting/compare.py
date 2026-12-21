"""Lesson 4.11: rewrite questions and measure, over the provisions with header line
from 4.10.

The search is dense (bge-m3, Qdrant, exact) and with BM25 from 4.3, with and without word
stems. The original question always comes along, after the pattern of the original papers:
- one search text: dense the mean of both vectors, with BM25 question and rewrite one
  after the other;
- step-back side by side: in turn one hit of the question, one of the general question;
- several versions: per provision the best similarity (multi-query) or RRF (RAG fusion).
Counted as in 4.10 (delivery rule, budget 2,100), judged as in 4.9.

Usage:
  uv run python compare.py hyde              # also: rewrite, multiple, stepback,
                                             #       keyword, hybrid
  uv run python compare.py verdicts hyde     # the verdicts for one table
  uv run python compare.py verdicts          # the seven key comparisons
  uv run python compare.py costs             # also: closeness, example, example 21
Your own rewrites: REWRITES=rewrites_qwen3-8b.jsonl uv run python compare.py hyde
"""
import dataclasses
import statistics
import sys
import time

import numpy as np
from nltk.stem.snowball import SnowballStemmer

import rewrite as R  # appends the folders from 4.10 and 4.9 to sys.path
from measure import difference_text, index, per_question, step_by_step
from units import read_laws, shorten

# compare.py from 4.10 and bm25.py from 4.3 under names of their own, because our
# compare.py has the same name
C10 = R.load(R.HERE.parent / "4.10-more-context" / "compare.py", "compare_4_10")
B = R.load(R.HERE.parent / "4.3-hybrid-search" / "bm25.py", "bm25_4_3")

COLLECTION = "rewrite_measure"
STEMMER = SnowballStemmer("english")
EXAMPLE_LINE = 37  # line in the test set: How early before the birth …?


# ---------- Joining rankings ----------
def rank(values) -> list[int]:
    """Numbers, the highest value first; on a tie the smaller number."""
    return sorted(range(len(values)), key=lambda i: (-values[i], i))


def normalized(v):
    return v / np.linalg.norm(v)


def side_by_side(a: list[int], b: list[int]) -> list[int]:
    """In turn one hit from a, one from b, a first; duplicates only once."""
    out, seen = [], set()
    for i in range(max(len(a), len(b))):
        for ranking in (a, b):
            if i < len(ranking) and ranking[i] not in seen:
                seen.add(ranking[i])
                out.append(ranking[i])
    return out


def best(values: list) -> np.ndarray:
    """Multi-query: per unit the best similarity over all versions."""
    return np.max(np.stack(values), axis=0)


def rrf(*rankings, k=60) -> list[int]:
    """Reciprocal rank fusion as in 4.3: per list 1 / (k + place)."""
    total = np.zeros(len(rankings[0]))
    for ranking in rankings:
        for place, i in enumerate(ranking, 1):
            total[i] += 1 / (k + place)
    return rank(total)


def scale(values):
    """As in 4.3: bring to 0 to 1."""
    spread = values.max() - values.min()
    return (values - values.min()) / spread if spread else np.zeros_like(values)


def weighted(dense, words, weight=0.8) -> list[int]:
    """Hybrid as in 4.3: 80 per cent meaning, 20 per cent keyword."""
    return rank(weight * scale(dense) + (1 - weight) * scale(words))


def stem(text: str) -> str:
    """The words from 4.3 (lower case, without stop words) brought to their stem."""
    return " ".join(STEMMER.stem(w) for w in B.words(text))


def new_evidence_word(evidence: str, question: str, rewritten: str) -> bool:
    """Does the rewrite bring a word of the evidence sentence that the question lacks?"""
    return bool((set(B.words(evidence)) - set(B.words(question)))
                & set(B.words(rewritten)))


# ---------- Searching ----------
class Search:
    """Structure 512 from 4.10, dense in Qdrant and with BM25. Scores remembered per text.
    The model loads only when the search is dense; embed and client can be replaced for
    tests."""

    def __init__(self, rewrites=None, collection=COLLECTION, embed=None, client=None):
        self.texts = read_laws()
        self.questions = C10.with_neighbourhood(self.texts, C10.read_test_set(self.texts))
        self.variant, self.merge = C10.build("structure 512", self.texts, {})
        units = [u.text for u in self.variant.units]
        self.bm25 = B.BM25(units)
        self.bm25_stem = B.BM25([stem(t) for t in units])
        self.rewrites = rewrites or R.read_rewrites(R.file(), self.questions)
        self.search_texts = [{"question": q["question"],
                              **{kind: self.rewrites[no][kind]["text"]
                                 for kind in R.PROMPTS},
                              "versions": R.versions(self.rewrites[no]["multiple"]["text"])}
                             for no, q in enumerate(self.questions, 1)]
        self.collection, self._embed, self._client = collection, embed, client
        self._measurement, self._values, self.done = None, {}, {}

    @property
    def measurement(self):
        """bge-m3 and Qdrant from 4.10, on the first dense use; the units go into a
        collection of their own."""
        if self._measurement is None:
            m = C10.Measurement(contexts={}, collection=self.collection, embed=self._embed,
                                client=self._client)
            units = self.variant.units
            index(m.client, [(u.source, u.text) for u in units],
                  m.embed([u.text for u in units]), self.collection)
            self._measurement = m
        return self._measurement

    def _qdrant(self, vector) -> np.ndarray:
        """Cosine to all units, exact; index = number of the unit."""
        from qdrant_client import models

        n = len(self.variant.units)
        points = self.measurement.client.query_points(
            self.collection, query=np.asarray(vector).tolist(), limit=n,
            search_params=models.SearchParams(exact=True)).points
        values = np.full(n, -1.0)
        for p in points:
            values[p.id] = p.score
        return values

    def _remembered(self, key, compute):
        if key not in self._values:
            self._values[key] = compute()
        return self._values[key]

    def dense(self, text: str) -> np.ndarray:
        return self._remembered(("dense", text),
                                lambda: self._qdrant(self.measurement.embed([text])[0]))

    def dense_mean(self, a: str, b: str) -> np.ndarray:
        """One search text from two: the mean of the vectors, back to length 1."""
        def compute():
            va, vb = self.measurement.embed([a, b])
            return self._qdrant(normalized(va + vb))
        return self._remembered(("mean", a, b), compute)

    def words(self, text: str) -> np.ndarray:
        return self._remembered(("bm25", text), lambda: np.asarray(self.bm25.scores(text)))

    def word_stem(self, text: str) -> np.ndarray:
        return self._remembered(("stem", text),
                                lambda: np.asarray(self.bm25_stem.scores(stem(text))))

    def cosine(self, a: str, b: str) -> float:
        va, vb = self.measurement.embed([a, b])
        return float(va @ vb)

    def search_time(self) -> float:
        """Seconds for one more search: embed the question and search in Qdrant, without
        a cache, on average over all questions."""
        m = self.measurement
        embed = self._embed or (lambda t: m.model.encode(t, normalize_embeddings=True))
        start = time.time()
        for q in self.questions:
            self._qdrant(embed([q["question"]])[0])
        return (time.time() - start) / len(self.questions)

    def measure(self, name: str):
        """Result of a way from WAYS over all questions, with the delivery rule from
        4.10."""
        if name not in self.done:
            _, _, way = WAYS[name]
            rankings = [way(self, x) for x in self.search_texts]
            r = C10.evaluate(self.variant, rankings, self.questions, self.merge)
            self.done[name] = dataclasses.replace(r, name=name)
        return self.done[name]


# ---------- Ways ----------
def dense(s, text):
    return rank(s.dense(text))


def bm25(s, text):
    return rank(s.words(text))


# Name: (kind of rewrite for the costs, searches per question, ranking from search s and
# the search texts x of one question).
# With BM25 the question always stands in the search text; step-back always side by side.
WAYS = {
    "no rewrite": (None, 1, lambda s, x: dense(s, x["question"])),
    "rewrite": ("rewrite", 1, lambda s, x: dense(s, x["rewrite"])),
    "rewrite + question": ("rewrite", 1, lambda s, x: rank(
        s.dense_mean(x["question"], x["rewrite"]))),
    "law words": ("law_words", 1, lambda s, x: dense(s, x["law_words"])),
    "law words + question": ("law_words", 1, lambda s, x: rank(
        s.dense_mean(x["question"], x["law_words"]))),
    "multi-query": ("multiple", 4, lambda s, x: rank(
        best([s.dense(t) for t in [x["question"], *x["versions"]]]))),
    "RAG fusion": ("multiple", 4, lambda s, x: rrf(
        *[dense(s, t) for t in [x["question"], *x["versions"]]])),
    "HyDE short + question": ("hyde_short", 1, lambda s, x: rank(
        s.dense_mean(x["question"], x["hyde_short"]))),
    "HyDE alone": ("hyde", 1, lambda s, x: dense(s, x["hyde"])),
    "HyDE + question": ("hyde", 1, lambda s, x: rank(
        s.dense_mean(x["question"], x["hyde"]))),
    "HyDE + question, RRF": ("hyde", 2, lambda s, x: rrf(
        dense(s, x["question"]), dense(s, x["hyde"]))),
    "step-back alone": ("stepback", 1, lambda s, x: dense(s, x["stepback"])),
    "step-back side by side": ("stepback", 2, lambda s, x: side_by_side(
        dense(s, x["question"]), dense(s, x["stepback"]))),
    "step-back averaged": ("stepback", 1, lambda s, x: rank(
        s.dense_mean(x["question"], x["stepback"]))),
    "step-back, RRF": ("stepback", 2, lambda s, x: rrf(
        dense(s, x["question"]), dense(s, x["stepback"]))),
    "BM25": (None, 1, lambda s, x: bm25(s, x["question"])),
    "BM25 stem": (None, 1, lambda s, x: rank(s.word_stem(x["question"]))),
    "BM25 rewrite": ("rewrite", 1,
                     lambda s, x: bm25(s, x["question"] + " " + x["rewrite"])),
    "BM25 law words": ("law_words", 1,
                       lambda s, x: bm25(s, x["question"] + " " + x["law_words"])),
    "BM25 RAG fusion": ("multiple", 4, lambda s, x: rrf(
        *[bm25(s, t) for t in [x["question"], *x["versions"]]])),
    "BM25 step-back": ("stepback", 2, lambda s, x: side_by_side(
        bm25(s, x["question"]), bm25(s, x["stepback"]))),
    "BM25 HyDE": ("hyde", 1, lambda s, x: bm25(s, x["question"] + " " + x["hyde"])),
    "BM25 stem HyDE": ("hyde", 1, lambda s, x: rank(
        s.word_stem(x["question"] + " " + x["hyde"]))),
    "hybrid weighted": (None, 2, lambda s, x: weighted(
        s.dense(x["question"]), s.words(x["question"]))),
    "hybrid RRF": (None, 2, lambda s, x: rrf(dense(s, x["question"]),
                                             bm25(s, x["question"]))),
}

TABLES = {
    "rewrite": ["no rewrite", "rewrite", "rewrite + question", "law words",
                "law words + question"],
    "multiple": ["no rewrite", "multi-query", "RAG fusion"],
    "hyde": ["no rewrite", "HyDE short + question", "HyDE alone", "HyDE + question",
             "HyDE + question, RRF"],
    "stepback": ["no rewrite", "step-back alone", "step-back side by side",
                 "step-back averaged", "step-back, RRF"],
    "keyword": ["BM25", "BM25 stem", "BM25 rewrite", "BM25 law words", "BM25 RAG fusion",
                "BM25 step-back", "BM25 HyDE"],
    "hybrid": ["no rewrite", "BM25", "hybrid weighted", "hybrid RRF"],
}
# The seven key comparisons, fixed after the trial runs and before this code ran.
KEY = [
    ("K1", "no rewrite", "law words", "MRR"),
    ("K2", "no rewrite", "RAG fusion", "MRR"),
    ("K3", "no rewrite", "HyDE + question", "MRR"),
    ("K4", "no rewrite", "HyDE + question", "B2100"),
    ("K5", "no rewrite", "step-back side by side", "MRR"),
    ("K6", "BM25", "BM25 HyDE", "MRR"),
    ("K7", "BM25", "BM25 HyDE", "B2100"),
]
# Verdicts per table: (label, old, new, metric). Without a K number: shown, but no key
# message.
VERDICTS = {
    "rewrite": [("", "no rewrite", "rewrite", "MRR"),
                ("", "no rewrite", "rewrite + question", "MRR"),
                ("K1", "no rewrite", "law words", "MRR"),
                ("", "no rewrite", "law words", "B2100"),
                ("", "no rewrite", "law words + question", "MRR")],
    "multiple": [("", "no rewrite", "multi-query", "MRR"),
                 ("K2", "no rewrite", "RAG fusion", "MRR"),
                 ("", "no rewrite", "RAG fusion", "B2100")],
    "hyde": [("", "no rewrite", "HyDE short + question", "MRR"),
             ("", "no rewrite", "HyDE alone", "MRR"),
             ("K3", "no rewrite", "HyDE + question", "MRR"),
             ("K4", "no rewrite", "HyDE + question", "B2100"),
             ("", "no rewrite", "HyDE + question, RRF", "MRR")],
    "stepback": [("", "no rewrite", "step-back alone", "MRR"),
                 ("K5", "no rewrite", "step-back side by side", "MRR"),
                 ("", "no rewrite", "step-back side by side", "B2100"),
                 ("", "no rewrite", "step-back averaged", "MRR"),
                 ("", "no rewrite", "step-back, RRF", "MRR")],
    "keyword": [("", "BM25", "BM25 stem", "MRR"),
                ("", "BM25", "BM25 rewrite", "MRR"),
                ("", "BM25", "BM25 law words", "MRR"),
                ("", "BM25", "BM25 RAG fusion", "B2100"),
                ("", "BM25", "BM25 step-back", "MRR"),
                ("K6", "BM25", "BM25 HyDE", "MRR"),
                ("K7", "BM25", "BM25 HyDE", "B2100"),
                ("", "BM25 HyDE", "BM25 stem HyDE", "MRR")],
    "hybrid": [("", "no rewrite", "hybrid weighted", "MRR"),
               ("", "no rewrite", "hybrid RRF", "MRR"),
               ("", "BM25", "hybrid weighted", "MRR")],
}


# ---------- Output ----------
HEAD = f"{'Way':<26}{'Searches':>9}{'MRR':>6}{'B2100':>7}{'s per question':>15}"
COSTS_HEAD = f"{'Rewrite':<15}{'Prompt':>8}{'Answer':>8}{'s mean':>9}{'s median':>10}" \
             f"{'Limit':>7}"
CLOSENESS_HEAD = f"{'Rewrite':<15}{'Cosine':>8}{'first 5 same':>14}" \
                 f"{'new evidence word':>19}"


def seconds(s, kind) -> list[float]:
    """Seconds per call from the file, for all questions."""
    return [s.rewrites[no][kind]["seconds"] for no in range(1, len(s.questions) + 1)]


def row(s, name: str) -> str:
    """Searches: how often per question the search runs; s per question: the rewrite
    (mean from the file)."""
    r, (kind, searches, _) = s.measure(name), WAYS[name]
    taken = f"{np.mean(seconds(s, kind)):.1f}" if kind else "–"
    return f"{name:<26}{searches:>9}{per_question(r, 'MRR').mean():>6.2f}" \
           f"{np.mean(r.budget[2100]):>7.2f}{taken:>15}"


def key_lines(s) -> list[str]:
    """The seven key comparisons. single: range without zero; strict: step by step over
    all seven (4.9)."""
    comparisons = [C10.compare(s.measure(old), s.measure(new), metric)
                   for _, old, new, metric in KEY]
    strict = step_by_step([c.p for c in comparisons])
    lines = [C10.KEY_HEAD]
    for (k, old, new, metric), c, st in zip(KEY, comparisons, strict):
        p = "<0.001" if c.p < 0.001 else f"{c.p:.3f}"
        yes = ["yes" if x else "no" for x in (c.word.startswith("holds"), st)]
        lines.append(f"{k + ' ' + new + ' vs ' + old:<50}{metric:>6}"
                     f"{difference_text(c.difference):>7}{p:>8}{yes[0]:>8}{yes[1]:>7}")
    return lines


def command_costs(s) -> list[str]:
    """Per kind: tokens in the prompt and in the answer, seconds, how often the limit of
    MAX_TOKENS was reached; and what one more search costs."""
    lines = [COSTS_HEAD]
    for kind in R.PROMPTS:
        every = [s.rewrites[no][kind] for no in range(1, len(s.questions) + 1)]
        taken = seconds(s, kind)
        lines.append(f"{kind:<15}{np.mean([x['prompt_tokens'] for x in every]):>8.0f}"
                     f"{np.mean([x['completion_tokens'] for x in every]):>8.0f}"
                     f"{np.mean(taken):>9.1f}{statistics.median(taken):>10.1f}"
                     f"{sum(x['cut_off'] for x in every):>7}")
    lines.append(f"One more search (embed the question, Qdrant): on average "
                 f"{s.search_time():.2f} s")
    return lines


def command_closeness(s) -> list[str]:
    """How close is the rewrite to the question? Cosine (bge-m3), how many of the first
    five hits are the same, and on how many questions it brings a new word of the evidence
    sentence."""
    lines = [CLOSENESS_HEAD]
    for kind in R.PROMPTS:
        cosine, same, new = [], [], 0
        for x, q in zip(s.search_texts, s.questions):
            rewritten = x["versions"] if kind == "multiple" else [x[kind]]
            first = set(dense(s, x["question"])[:5])
            cosine += [s.cosine(x["question"], t) for t in rewritten]
            same += [len(first & set(dense(s, t)[:5])) for t in rewritten]
            new += any(new_evidence_word(q["evidence"], x["question"], t)
                       for t in rewritten)
        lines.append(f"{kind:<15}{np.mean(cosine):>8.2f}{np.mean(same):>14.1f}"
                     f"{f'{new} of {len(s.questions)}':>19}")
    return lines


def command_example(s, no: int = EXAMPLE_LINE) -> list[str]:
    """Places of the first hit for one question, dense and with BM25."""
    q = s.questions[no - 1]

    def place(name):
        p = s.measure(name).ranks[no - 1]
        return "–" if p is None else str(p)

    def budget(name):
        return "yes" if s.measure(name).budget[2100][no - 1] else "no"

    # short name in the output: name in WAYS
    dense_ = {"none": "no rewrite", "law words": "law words",
              "HyDE + question": "HyDE + question", "step-back": "step-back side by side"}
    keyword = {"none": "BM25", "stem": "BM25 stem", "HyDE": "BM25 HyDE",
               "stem HyDE": "BM25 stem HyDE"}
    return [shorten(f"Line {no}: {q['question']}"),
            shorten(f"Evidence: {q['evidence']}"),
            "Place of the first hit (– = not found):",
            "  dense: " + " · ".join(f"{k} {place(n)}" for k, n in dense_.items()),
            "  BM25:  " + " · ".join(f"{k} {place(n)}" for k, n in keyword.items()),
            "Evidence within the budget of 2,100 tokens, BM25:",
            "  " + " · ".join(f"{k} {budget(n)}" for k, n in keyword.items())]


def output(s, arguments: list[str]) -> list[str]:
    """The lines for one command."""
    command = arguments[0]
    if command in TABLES:
        return [HEAD] + [row(s, name) for name in TABLES[command]]
    if arguments == ["verdicts"]:
        return key_lines(s)
    if command == "verdicts":
        return [C10.verdict_line(k, s.measure(old), s.measure(new), metric)
                for k, old, new, metric in VERDICTS[arguments[1]]]
    if command == "costs":
        return command_costs(s)
    if command == "closeness":
        return command_closeness(s)
    return command_example(s, *map(int, arguments[1:]))


def valid(a: list[str]) -> bool:
    return (a in ([t] for t in TABLES) or a in (["verdicts"], ["costs"], ["closeness"],
                                                 ["example"])
            or (len(a) == 2 and a[0] == "verdicts" and a[1] in VERDICTS)
            or (len(a) == 2 and a[0] == "example" and a[1].isdigit()
                and 1 <= int(a[1]) <= 64))


def main():
    arguments = sys.argv[1:]
    if valid(arguments):
        print("\n".join(output(Search(), arguments)))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
