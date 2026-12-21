"""Lesson 4.10: measuring more context per chunk, at the same budget.

Counted on what is delivered (delivery rule from units.py):
- Hit: a delivered text from the right file holds the whole evidence sentence.
- Neighbourhood: it holds the evidence sentence with the sentence before and after from
  the same provision, in one piece (at the start of a provision only with the sentence
  after). An approximation: whether the neighbours help to answer, only the answer shows.

The search runs in Qdrant, exactly, over all units. Bootstrap, verdicts and the strict
reckoning come unchanged from 4.9 (measure.py).

Usage:
  uv run python compare.py neighbourhood             # the neighbourhood on the example
  uv run python compare.py parent-child              # table parent-child
  uv run python compare.py verdicts parent-child     # its verdicts
  uv run python compare.py window | context          # tables sentence window, context
  uv run python compare.py verdicts window | verdicts context
  uv run python compare.py verdicts                  # the seven key comparisons
"""
import dataclasses
import sys
import time
from dataclasses import dataclass, field

import numpy as np

import context_sentences as K
import units as U  # also appends the folder from 4.9 to sys.path
from chunking import flat
from measure import (MODEL, Result, bootstrap, connect, difference_text, index, number,
                     p_value, per_question, rankings, read_test_set, step_by_step, word)

BUDGETS = (1100, 2100)
COLLECTION = "law_units"
EXAMPLE_LINE = U.EXAMPLE_LINE  # line in the test set, counted from 1


# ---------- Neighbourhood ----------
def neighbourhood(texts: dict, question: dict) -> tuple[str, str, str]:
    """(sentence before, evidence sentences, sentence after) in the same provision; empty
    where there is none."""
    evidence = flat(question["evidence"])
    for _, s in U.provision_sentences(texts[question["source"]]):
        for end in range(len(s)):
            for begin in range(end, -1, -1):  # the shortest run of sentences with it
                if evidence in flat(" ".join(s[begin:end + 1])):
                    before = s[begin - 1] if begin > 0 else ""
                    after = s[end + 1] if end + 1 < len(s) else ""
                    return before, " ".join(s[begin:end + 1]), after
    return "", question["evidence"], ""


def neighbourhood_target(texts: dict, question: dict) -> str:
    return flat(" ".join(t for t in neighbourhood(texts, question) if t))


def with_neighbourhood(texts: dict, questions: list[dict]) -> list[dict]:
    """Copies of the questions with the field "neighbourhood"."""
    return [{**q, "neighbourhood": neighbourhood_target(texts, q)} for q in questions]


# ---------- Evaluating ----------
@dataclass
class ResultNeighbourhood(Result):
    neighbourhood: dict = field(default_factory=dict)  # budget → per question: in it?


def run_around(positions: set, p: int) -> list[int]:
    """The positions from the set that hang together directly with p."""
    begin, end = p, p
    while begin - 1 in positions:
        begin -= 1
    while end + 1 in positions:
        end += 1
    return list(range(begin, end + 1))


def hits_per_step(variant, steps, question, merge=True):
    """Per step: is the evidence sentence (the neighbourhood) now in a delivered text?
    Merged, the text counts to which the new positions belong."""
    evidence, target = flat(question["evidence"]), flat(question["neighbourhood"])
    delivered, hits, covers = set(), [], []
    for source, positions, _ in steps:
        if source != question["source"]:
            hits.append(False)
            covers.append(False)
            continue
        if merge:
            delivered.update(positions)
            positions = run_around(delivered, positions[0])
        text = flat(U.text_of(variant, source, positions))
        hits.append(evidence in text)
        covers.append(target in text)
    return hits, covers


def evaluate(variant, rankings_, questions, merge=True, budgets=BUDGETS,
             seconds=0.0) -> ResultNeighbourhood:
    """rankings_: per question all units, the most similar first. Questions with the
    field "neighbourhood"."""
    ranks, three = [], []
    budget, around = {b: [] for b in budgets}, {b: [] for b in budgets}
    for q, ranking in zip(questions, rankings_):
        steps = U.steps(variant, ranking, merge)
        hits, covers = hits_per_step(variant, steps, q, merge)
        ranks.append(hits.index(True) + 1 if True in hits else None)
        for b in budgets:
            n = U.within_budget(steps, b)
            budget[b].append(any(hits[:n]))
            around[b].append(any(covers[:n]))
        three.append(sum(cost for _, _, cost in steps[:3]))
    tok = np.mean([U.tokens_of_text(u.text) for u in variant.units])
    return ResultNeighbourhood(variant.name, len(variant.units), float(tok), ranks,
                               budget, {3: float(np.mean(three))}, seconds, around)


# ---------- Comparing ----------
def as_neighbourhood(r: ResultNeighbourhood) -> Result:
    """A copy whose budget columns count the neighbourhood: so bootstrap and verdict from
    4.9 reckon with "N2100" as with "B2100"."""
    return Result(r.name, r.chunks, r.mean_tokens, r.ranks, r.neighbourhood, r.tokens_at_k,
                  r.seconds)


@dataclass
class Comparison:
    metric: str
    difference: float
    low: float
    high: float
    word: str
    p: float
    better: int  # questions on which new is better
    worse: int


def compare(old, new, metric: str) -> Comparison:
    """metric: "MRR", "B2100", "N1100" or "N2100"."""
    if metric.startswith("N"):
        old, new, metric_b = as_neighbourhood(old), as_neighbourhood(new), "B" + metric[1:]
    else:
        metric_b = metric
    diff = per_question(new, metric_b) - per_question(old, metric_b)
    low, high = bootstrap(old, new, metric_b)
    return Comparison(metric, float(diff.mean()), float(low), float(high), word(low, high),
                      p_value(old, new, metric_b), int((diff > 0).sum()),
                      int((diff < 0).sum()))


# ---------- Variants ----------
# Name → (builder, merge). A builder gets the laws and the context sentences.
# S512: structure 512; hdr: the header line; ctx: the context sentence of the model.
VARIANTS = {
    "recursive 128": (lambda t, c: U.small_chunks(t), True),
    "recursive 128 separate": (lambda t, c: U.small_chunks(t), False),
    "structure 512": (lambda t, c: U.structure(t), True),
    "structure 512 no header": (lambda t, c: U.structure(t, header=False), True),
    "structure 1024": (lambda t, c: U.structure(t, max_tokens=1024), True),
    "parent-child": (lambda t, c: U.parent_child(t), True),
    "parent-child no header": (lambda t, c: U.parent_child(t, child_header=False), True),
    "parent-child sentences": (lambda t, c: U.parent_child(t, children="sentences"), True),
    "parent-child 1024": (lambda t, c: U.parent_child(t, max_tokens=1024), True),
    "window ±2": (lambda t, c: U.sentence_window(t, header=False), True),
    "window ±2 +header": (lambda t, c: U.sentence_window(t), True),
    "window ±1 +header": (lambda t, c: U.sentence_window(t, w=1), True),
    "window ±2 separate": (lambda t, c: U.sentence_window(t, header=False), False),
    "S512 +ctx": (lambda t, c: U.with_context(t, c, header=False), True),
    "S512 +hdr +ctx": (lambda t, c: U.with_context(t, c), True),
    "S512 +hdr +ctx (search)": (lambda t, c: U.with_context(t, c, when_delivering=False),
                                True),
}
# Only these three need the context sentences from contexts.jsonl.
WITH_CONTEXT = {"S512 +ctx", "S512 +hdr +ctx", "S512 +hdr +ctx (search)"}

# The seven key comparisons, fixed in the German original before its code ran; kept.
KEY = [
    ("K1", "recursive 128", "parent-child", "N2100"),
    ("K2", "structure 512", "parent-child", "MRR"),
    ("K3", "recursive 128", "window ±2 +header", "N2100"),
    ("K4", "window ±2", "window ±2 +header", "MRR"),
    ("K5", "structure 512 no header", "S512 +ctx", "MRR"),
    ("K6", "structure 512", "S512 +ctx", "MRR"),
    ("K7", "structure 512", "S512 +hdr +ctx", "MRR"),
]


def build(name: str, texts: dict, contexts: dict):
    """The variant with its name and whether it merges."""
    builder, merge = VARIANTS[name]
    return dataclasses.replace(builder(texts, contexts), name=name), merge


# ---------- Measuring through Qdrant ----------
class Measurement:
    """Loads laws, test set and Qdrant once; then measures as many variants as you like.
    embed and client can be replaced for tests."""

    def __init__(self, contexts=None, collection=COLLECTION, embed=None, client=None):
        self.texts = U.read_laws()
        self.questions = with_neighbourhood(self.texts, read_test_set(self.texts))
        self._contexts = contexts  # None: the included ones, read on first use
        self.collection = collection
        self.client = client or connect()
        self._embed, self._model, self._vectors = embed, None, {}
        self.question_vectors = self.embed([q["question"] for q in self.questions])
        self.done = {}

    @property
    def contexts(self) -> dict:
        """The context sentences from contexts.jsonl, read only when a variant needs
        them: if the file no longer fits, commands without context sentences still run."""
        if self._contexts is None:
            self._contexts = (K.read_contexts(K.INCLUDED, self.texts)
                              if K.INCLUDED.exists() else {})
        return self._contexts

    @property
    def model(self):
        """bge-m3, loaded on first use (with_frameworks.py uses it too)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # the import takes time

            self._model = SentenceTransformer(MODEL)
        return self._model

    def embed(self, texts: list[str]):
        """Vectors per text, remembered: variants with the same units do not compute
        anew."""
        new = [t for t in dict.fromkeys(texts) if t not in self._vectors]
        if new:
            vectors = (self._embed(new) if self._embed else
                       self.model.encode(new, normalize_embeddings=True, batch_size=8))
            self._vectors.update(zip(new, vectors))
        return np.stack([self._vectors[t] for t in texts])

    def measure(self, name: str) -> ResultNeighbourhood:
        if name not in self.done:
            start = time.time()
            contexts = self.contexts if name in WITH_CONTEXT else {}
            v, merge = build(name, self.texts, contexts)
            vectors = self.embed([u.text for u in v.units])
            index(self.client, [(u.source, u.text) for u in v.units], vectors,
                  self.collection)
            seconds = time.time() - start  # building and embedding
            lists = rankings(self.client, self.question_vectors, self.collection)
            self.done[name] = evaluate(v, lists, self.questions, merge, seconds=seconds)
        return self.done[name]


# ---------- Output ----------
HEAD = f"{'Variant':<27}{'Units':>6}{'avg tok':>8}{'MRR':>6}{'B2100':>7}{'N1100':>7}" \
       f"{'N2100':>7}{'Tok@3':>7}"
KEY_HEAD = f"{'Comparison (new vs old)':<50}{'Metric':>6}{'Diff':>7}{'p':>8}" \
           f"{'single':>8}{'strict':>7}"


def row(r: ResultNeighbourhood) -> str:
    """Units: search units (vectors); avg tok per search unit; Tok@3: the first three
    hits."""
    mean = {m: per_question(r, m).mean() for m in ("MRR", "B2100")}
    n1, n2 = (np.mean(r.neighbourhood[b]) for b in (1100, 2100))
    return f"{r.name:<27}{number(r.chunks):>6}{r.mean_tokens:>8.0f}{mean['MRR']:>6.2f}" \
           f"{mean['B2100']:>7.2f}{n1:>7.2f}{n2:>7.2f}{number(r.tokens_at_k[3]):>7}"


def verdict_line(label: str, old, new, metric: str) -> str:
    """"K1 parent-child vs recursive 128: N2100 +0.14, holds (+9/−0)": in brackets, on how
    many questions new is better and on how many worse."""
    c = compare(old, new, metric)
    return (f"{label} {new.name} vs {old.name}: {metric} {difference_text(c.difference)}, "
            f"{c.word} (+{c.better}/−{c.worse})").lstrip()


def key_lines(m) -> list[str]:
    """The seven key comparisons. single: range without zero; strict: step by step over
    all seven (4.9)."""
    comparisons = [compare(m.measure(old), m.measure(new), metric)
                   for _, old, new, metric in KEY]
    strict = step_by_step([c.p for c in comparisons])
    lines = [KEY_HEAD]
    for (k, old, new, metric), c, s in zip(KEY, comparisons, strict):
        p = "<0.001" if c.p < 0.001 else f"{c.p:.3f}"
        yes = ["yes" if x else "no" for x in (c.word.startswith("holds"), s)]
        lines.append(f"{k + ' ' + new + ' vs ' + old:<50}{metric:>6}"
                     f"{difference_text(c.difference):>7}{p:>8}{yes[0]:>8}{yes[1]:>7}")
    return lines


TABLES = {
    "parent-child": ["recursive 128 separate", "recursive 128", "structure 512",
                     "parent-child", "parent-child no header", "parent-child sentences"],
    "window": ["recursive 128", "structure 512", "window ±2", "window ±2 +header",
               "window ±1 +header"],
    "context": ["structure 512 no header", "structure 512", "S512 +ctx",
                "S512 +hdr +ctx", "S512 +hdr +ctx (search)"],
}
# Verdicts per part: (label, old, new, metric). Without a K number: shown, but no key
# message.
VERDICTS = {
    "parent-child": [("", "recursive 128 separate", "recursive 128", "N2100"),
                     ("K1", "recursive 128", "parent-child", "N2100"),
                     ("Check", "recursive 128", "parent-child", "B2100"),
                     ("K2", "structure 512", "parent-child", "MRR"),
                     ("", "parent-child no header", "parent-child", "MRR"),
                     ("", "structure 1024", "parent-child 1024", "MRR")],
    "window": [("", "structure 512", "window ±2", "MRR"),
               ("K4", "window ±2", "window ±2 +header", "MRR"),
               ("K3", "recursive 128", "window ±2 +header", "N2100"),
               ("", "structure 512", "window ±2 +header", "MRR"),
               ("", "structure 512", "window ±2 +header", "N2100"),
               ("", "window ±1 +header", "window ±2 +header", "MRR")],
    "context": [("", "structure 512 no header", "structure 512", "MRR"),
                ("K5", "structure 512 no header", "S512 +ctx", "MRR"),
                ("K6", "structure 512", "S512 +ctx", "MRR"),
                ("K7", "structure 512", "S512 +hdr +ctx", "MRR"),
                ("", "S512 +hdr +ctx", "S512 +hdr +ctx (search)", "N2100")],
}


def output(m, arguments: list[str]) -> list[str]:
    """The lines for a command (except neighbourhood)."""
    if arguments == ["verdicts"]:
        return key_lines(m)
    if arguments[0] == "verdicts":
        return [verdict_line(k, m.measure(old), m.measure(new), metric)
                for k, old, new, metric in VERDICTS[arguments[1]]]
    return [HEAD] + [row(m.measure(name)) for name in TABLES[arguments[0]]]


def command_neighbourhood(texts: dict, questions: list[dict]) -> list[str]:
    q = questions[EXAMPLE_LINE - 1]
    before, middle, after = neighbourhood(texts, q)
    places = [neighbourhood(texts, x) for x in questions]
    no_before = sum(b == "" for b, _, _ in places)
    no_after = sum(a == "" for _, _, a in places)
    alone = sum(b == a == "" for b, _, a in places)
    before = before or "— (the evidence sentence begins the provision)"
    return [U.shorten(f"Question (line {EXAMPLE_LINE}): {q['question']}"),
            U.shorten(f"Sentence before:  {before}"),
            U.shorten(f"Evidence:         {middle}"),
            U.shorten(f"Sentence after:   {after or '—'}"),
            "Neighbourhood: evidence sentence and neighbours in one piece, in one text.",
            f"Test set: {no_before} of {len(questions)} without a sentence before, "
            f"{no_after} without one after, {alone} alone."]


def main():
    arguments = sys.argv[1:]
    valid = (arguments in ([name] for name in TABLES) or arguments == ["verdicts"]
             or (len(arguments) == 2 and arguments[0] == "verdicts"
                 and arguments[1] in VERDICTS))
    if arguments == ["neighbourhood"]:
        texts = U.read_laws()
        print("\n".join(command_neighbourhood(texts, with_neighbourhood(
            texts, read_test_set(texts)))))
    elif valid:
        print("\n".join(output(Measurement(), arguments)))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
