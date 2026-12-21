"""Measuring chunking: split with a variant, embed into Qdrant, the whole ranking per
question.

A hit is a chunk from the right file that contains the whole evidence sentence.

    uv run python measure.py fixed | overlap | recursive | sentence_level | semantic
    uv run python measure.py structure | budget | k | anchor
    uv run python measure.py verdicts strategies | verdicts sizes
"""
import json
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

from chunking import (
    HERE,
    fixed,
    flat,
    n_tokens,
    read_laws,
    recursive,
    semantic,
    structure,
)

COLLECTION = "law_chunks"
MODEL = "BAAI/bge-m3"
# budgets in tokens; 1,100 and 2,100 lie just above the multiples of 128 to 1,024
BUDGETS = (600, 1100, 1600, 2100, 3100, 4100)
KS = (1, 2, 3, 4, 5, 6, 8)
NARROW = 0.005  # a limit this close to zero: the verdict is on a knife edge
NO_SENTENCES = ("\n\n", "\n", " ")

VARIANTS = {
    "fixed 128": lambda t, e: fixed(t, 128),
    "fixed 256": lambda t, e: fixed(t, 256),
    "fixed 512": lambda t, e: fixed(t, 512),
    "fixed 1024": lambda t, e: fixed(t, 1024),
    "fixed 256 +10%": lambda t, e: fixed(t, 256, 0.1),
    "fixed 256 +20%": lambda t, e: fixed(t, 256, 0.2),
    "fixed 512 +10%": lambda t, e: fixed(t, 512, 0.1),
    "fixed 512 +20%": lambda t, e: fixed(t, 512, 0.2),
    "recursive 256": lambda t, e: recursive(t, 256),
    "recursive 512": lambda t, e: recursive(t, 512),
    "recursive 1024": lambda t, e: recursive(t, 1024),
    "recursive 512 +20%": lambda t, e: recursive(t, 512, 0.2),
    "recursive 256 no sent.": lambda t, e: recursive(t, 256, separators=NO_SENTENCES),
    "recursive 512 no sent.": lambda t, e: recursive(t, 512, separators=NO_SENTENCES),
    "semantic p90": lambda t, e: semantic(t, e, 90),
    "semantic p95": lambda t, e: semantic(t, e, 95),
    "structure 512 no header": lambda t, e: structure(t, 512, with_header=False),
    "structure 512": lambda t, e: structure(t, 512),
    "structure 1024": lambda t, e: structure(t, 1024),
}

# The nine key comparisons, fixed before measuring: (name, old, new, main metric)
KEY = [
    ("K1", "fixed 512", "fixed 512 +20%", "MRR"),
    ("K2", "fixed 512", "recursive 512", "MRR"),
    ("K3", "recursive 512", "recursive 512 +20%", "MRR"),
    ("K4", "recursive 512", "semantic p90", "MRR"),
    ("K5", "recursive 512", "structure 512", "MRR"),
    ("K6", "structure 512 no header", "structure 512", "MRR"),
    ("K7a", "fixed 128", "fixed 512", "B2100"),
    ("K7b", "fixed 512", "fixed 1024", "B2100"),
    ("K7c", "recursive 512", "recursive 1024", "B2100"),
]


def read_test_set(texts, file=HERE / "test_set_laws.jsonl"):
    """Questions with evidence sentence and anchor. Checks: the evidence is in its file
    and exactly once in the whole collection; the anchor is in the evidence."""
    lines = file.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    everything = flat(" ".join(texts.values()))
    for q in questions:
        evidence = flat(q["evidence"])
        if evidence not in flat(texts[q["source"]]) or everything.count(evidence) != 1:
            raise ValueError(f"Evidence not exactly once in {q['source']}: {evidence[:60]}")
        if flat(q["anchor"]) not in evidence:
            raise ValueError(f"Anchor not in the evidence: {q['anchor']}")
    return questions


@dataclass
class Result:
    name: str
    chunks: int
    mean_tokens: float
    ranks: list  # per question the rank of the first hit, None without a hit
    budget: dict  # budget → per question: a hit among the chunks that fit in?
    tokens_at_k: dict  # k → mean tokens of the first k chunks
    seconds: float = 0.0


def evaluate(name, chunks, tokens, rankings, questions, target="evidence", budgets=BUDGETS,
             ks=KS, seconds=0.0):
    """chunks: (file, text); rankings: per question all chunks, the most similar first."""
    texts = [flat(t) for _, t in chunks]
    tokens = np.asarray(tokens)
    ranks, budget, at_k = [], {b: [] for b in budgets}, {k: [] for k in ks}
    for q, ranking in zip(questions, rankings):
        wanted = flat(q[target])
        good = [chunks[i][0] == q["source"] and wanted in texts[i] for i in ranking]
        ranks.append(good.index(True) + 1 if True in good else None)
        total = np.cumsum(tokens[ranking])  # tokens of the first 1, 2, 3 … chunks
        for b in budgets:
            n = max(1, int(np.searchsorted(total, b, side="right")))  # this many fit in
            budget[b].append(any(good[:n]))
        for k in ks:
            at_k[k].append(total[k - 1])
    return Result(name, len(chunks), float(tokens.mean()), ranks, budget,
                  {k: float(np.mean(v)) for k, v in at_k.items()}, seconds)


def per_question(r, metric):
    """One number per question: a hit yes (1) or no (0), for MRR 1 divided by the rank."""
    if metric == "MRR":
        return np.array([1 / p if p else 0.0 for p in r.ranks])
    if metric.startswith("B"):
        return np.array(r.budget[int(metric[1:])], dtype=float)
    limit = int(metric[4:])  # "Hit@3" → 3
    return np.array([1.0 if p and p <= limit else 0.0 for p in r.ranks])


def metrics(r):
    m = {metric: per_question(r, metric).mean() for metric in ("Hit@1", "Hit@3", "Hit@5",
                                                                "MRR")}
    m.update({f"B{b}": per_question(r, f"B{b}").mean() for b in r.budget})
    m["cut"] = sum(p is None for p in r.ranks)
    m["Tok@3"] = r.tokens_at_k.get(3)
    return m


def draws(old, new, metric, count=10_000):
    """As in 4.5: draw questions with replacement, per draw the mean difference."""
    difference = per_question(new, metric) - per_question(old, metric)
    rng = np.random.default_rng(0)
    rows = rng.integers(0, len(difference), size=(count, len(difference)))
    return difference[rows].mean(axis=1), difference


def bootstrap(old, new, metric):
    return np.percentile(draws(old, new, metric)[0], [2.5, 97.5])


def word(low, high):
    """The word for the range: no difference, holds (perhaps narrowly) or chance."""
    if low == high == 0:
        return "no difference"
    if low > 0 or high < 0:  # the whole range on one side of zero
        return "holds, narrowly" if min(abs(low), abs(high)) < NARROW else "holds"
    return "may be chance"


def verdict(old, new, metric):
    return word(*bootstrap(old, new, metric))


def p_value(old, new, metric):
    """How often does a draw land on the other side of zero? Doubled, because we ask in
    both directions. Small means: without a real difference this would rarely happen."""
    means, difference = draws(old, new, metric)
    if not difference.any():
        return 1.0
    return float(min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean())))


def step_by_step(p_values, alpha=0.05):
    """Strict with many comparisons: the smallest p-value must lie below alpha / m, the
    second smallest below alpha / (m − 1) and so on. The first one that fails ends the
    series."""
    holds = [False] * len(p_values)
    for j, i in enumerate(sorted(range(len(p_values)), key=lambda i: p_values[i])):
        if p_values[i] > alpha / (len(p_values) - j):
            break
        holds[i] = True
    return holds


# ---------- Qdrant ----------
def connect():
    from dotenv import load_dotenv
    from qdrant_client import QdrantClient

    load_dotenv()
    return QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


def index(client, chunks, vectors, collection=COLLECTION):
    """Create the collection anew; number = position in the list of chunks."""
    from qdrant_client import models

    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(collection, vectors_config=models.VectorParams(
        size=len(vectors[0]), distance=models.Distance.COSINE))
    points = [models.PointStruct(id=i, vector=v.tolist(), payload={"source": s, "text": t})
              for i, ((s, t), v) in enumerate(zip(chunks, vectors))]
    for start in range(0, len(points), 256):
        client.upsert(collection, points=points[start:start + 256], wait=True)


def rankings(client, question_vectors, collection=COLLECTION):
    """Per question all chunks (limit = number of chunks), searched exactly; with the same
    score the smaller number first. MRR and budget need the whole list."""
    from qdrant_client import models

    count = client.count(collection).count
    lists = []
    for v in question_vectors:
        points = client.query_points(collection, query=np.asarray(v).tolist(), limit=count,
                                     search_params=models.SearchParams(exact=True)).points
        lists.append([p.id for p in sorted(points, key=lambda p: (-p.score, p.id))])
    return lists


# ---------- measuring one variant ----------
class Measurement:
    """Loads laws, test set, model and Qdrant once; then measures as many variants as
    you like."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # slow import: only here

        self.texts = read_laws()
        self.questions = read_test_set(self.texts)
        self.model = SentenceTransformer(MODEL)
        self.client = connect()
        self.question_vectors = self.embed([q["question"] for q in self.questions])
        self.done = {}

    def embed(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, batch_size=8)

    def measure(self, name, target="evidence", splitter=None):
        """splitter(text) → chunks, for variants outside VARIANTS (with_frameworks.py)."""
        if (name, target) not in self.done:
            start = time.time()
            split = (lambda t, e: splitter(t)) if splitter else VARIANTS[name]
            chunks = [(s, c) for s, text in self.texts.items()
                      for c in split(text, self.embed)]
            index(self.client, chunks, self.embed([c for _, c in chunks]))
            seconds = time.time() - start  # splitting and embedding
            lists = rankings(self.client, self.question_vectors)
            tokens = [n_tokens(c) for _, c in chunks]
            for t in ("evidence", "anchor"):
                self.done[name, t] = evaluate(name, chunks, tokens, lists, self.questions,
                                              target=t, seconds=seconds)
        return self.done[name, target]


# ---------- output ----------
def number(n) -> str:
    return f"{n:,.0f}"  # 1100 → "1,100"


HEAD = f"{'Variant':<26}{'Chunks':>7}{'avg tok':>8}{'cut':>5}{'Hit@3':>6}{'MRR':>6}" \
       f"{'B2100':>7}{'Tok@3':>7}"


def row(r, time_taken=False):
    """"cut": questions whose evidence sentence is in no chunk as a whole."""
    m = metrics(r)
    text = f"{r.name:<26}{r.chunks:>7}{r.mean_tokens:>8.0f}{m['cut']:>5}" \
           f"{m['Hit@3']:>6.2f}{m['MRR']:>6.2f}{m['B2100']:>7.2f}{number(m['Tok@3']):>7}"
    return f"{text}{r.seconds:>6.0f} s" if time_taken else text


def difference_text(difference: float) -> str:
    """+0.10 or -0.06; what is zero to two places as ±0.00 (no "-0.00")."""
    return "±0.00" if abs(difference) < 0.005 else f"{difference:+.2f}"


def verdict_line(k, old, new, metric):
    """"K1 fixed 512 +20% vs fixed 512: MRR +0.10  holds\""""
    difference = per_question(new, metric).mean() - per_question(old, metric).mean()
    w = verdict(old, new, metric)
    text = f"{k} {new.name} vs {old.name}: {metric} {difference_text(difference)}  {w}"
    return text.lstrip()


def table(m, names, key=(), time_taken=False):
    head = f"{HEAD}{'Time':>8}" if time_taken else HEAD
    lines = [head] + [row(m.measure(n), time_taken) for n in names]
    for k, old, new, metric in KEY:
        if k in key:
            lines.append(verdict_line(k, m.measure(old), m.measure(new), metric))
    return lines


def command_sentence_level(m):
    lines = table(m, ["recursive 256", "recursive 256 no sent.", "recursive 512",
                      "recursive 512 no sent."])
    for size in (256, 512):
        lines.append(verdict_line("", m.measure(f"recursive {size}"),
                                  m.measure(f"recursive {size} no sent."), "MRR"))
    lines.append(verdict_line("", m.measure("fixed 512 +20%"), m.measure("recursive 512"),
                              "MRR"))
    return lines


def command_fixed(m):
    lines = table(m, ["fixed 128", "fixed 256", "fixed 512", "fixed 1024"],
                  key=("K7a", "K7b"))
    # with the same number of chunks instead of the same budget
    lines.append(verdict_line("", m.measure("fixed 512"), m.measure("fixed 1024"), "Hit@3"))
    return lines


def command_budget(m):
    """Hits when you take chunks in the order of the ranking until the budget is full."""
    names = ["fixed 512", "fixed 1024", "recursive 256", "recursive 512", "recursive 1024",
             "structure 512"]
    lines = [f"{'Budget in tokens':<22}" + "".join(f"{number(b):>7}" for b in BUDGETS)]
    for n in names:
        r = m.measure(n)
        lines.append(f"{n:<22}" + "".join(f"{per_question(r, f'B{b}').mean():>7.2f}"
                                          for b in BUDGETS))
    close = verdict_line("", m.measure("recursive 512"), m.measure("recursive 1024"),
                         "B1100")
    return lines + [close]


def command_k(m):
    """Hit@k and how many tokens the first k chunks cost on average."""
    lines = [f"{'k':<22}" + "".join(f"{k:>7}" for k in KS)]
    for n in ("recursive 512", "structure 512"):
        r = m.measure(n)
        hits = [per_question(r, f"Hit@{k}").mean() for k in KS]
        lines.append(f"{n + ' hits':<22}" + "".join(f"{h:>7.2f}" for h in hits))
        lines.append(f"{n + ' tokens':<22}" + "".join(f"{number(r.tokens_at_k[k]):>7}"
                                                      for k in KS))
    return lines


def command_anchor(m):
    """Hits on the whole evidence sentence against hits on the anchor, the words with the
    answer."""
    head = f"{'Variant':<22}{'cut evid.':>11}{'cut anchor':>12}{'B2100 evid.':>13}" \
           f"{'B2100 anchor':>14}"
    lines = [head]
    for n in ("fixed 128", "fixed 256", "fixed 512", "fixed 1024", "recursive 512",
              "structure 512"):
        e, a = metrics(m.measure(n)), metrics(m.measure(n, "anchor"))
        lines.append(f"{n:<22}{e['cut']:>11}{a['cut']:>12}{e['B2100']:>13.2f}"
                     f"{a['B2100']:>14.2f}")
    lines.append(verdict_line("On the anchor,", m.measure("fixed 128", "anchor"),
                              m.measure("fixed 512", "anchor"), "B2100"))
    return lines


def verdicts(m, group):
    """The nine key comparisons. single: range without zero; strict: step by step."""
    p_values = [p_value(m.measure(old), m.measure(new), metric)
                for _, old, new, metric in KEY]
    strict = step_by_step(p_values)
    single = [verdict(m.measure(old), m.measure(new), metric).startswith("holds")
              for _, old, new, metric in KEY]
    head = f"{'Comparison (new vs old)':<50}{'Metric':>7}{'Diff':>7}{'p':>8}" \
           f"{'single':>7}{'strict':>7}"
    lines = [head]
    for i, (k, old, new, metric) in enumerate(KEY):
        if k.startswith("K7") != (group == "sizes"):
            continue
        difference = difference_text(per_question(m.measure(new), metric).mean()
                                     - per_question(m.measure(old), metric).mean())
        p = "<0.001" if p_values[i] < 0.001 else f"{p_values[i]:.3f}"
        yes = ["yes" if x else "no" for x in (single[i], strict[i])]
        lines.append(f"{k + ' ' + new + ' vs ' + old:<50}{metric:>7}{difference:>7}{p:>8}"
                     f"{yes[0]:>7}{yes[1]:>7}")
    if group == "sizes":
        lines.append(f"Holds: single {sum(single)} of 9, strict {sum(strict)} of 9")
    return lines


COMMANDS = {
    "fixed": command_fixed,
    "overlap": lambda m: table(m, ["fixed 256", "fixed 256 +10%", "fixed 256 +20%",
                                   "fixed 512", "fixed 512 +10%", "fixed 512 +20%"],
                               key=("K1",)),
    "recursive": lambda m: table(m, ["recursive 256", "recursive 512", "recursive 1024",
                                     "recursive 512 +20%"], key=("K2", "K3", "K7c")),
    "sentence_level": command_sentence_level,
    "semantic": lambda m: table(m, ["recursive 512", "semantic p90", "semantic p95"],
                                key=("K4",), time_taken=True),
    "structure": lambda m: table(m, ["recursive 512", "structure 512 no header",
                                     "structure 512", "structure 1024"], key=("K5", "K6")),
    "budget": command_budget,
    "k": command_k,
    "anchor": command_anchor,
}


def main():
    command, *rest = sys.argv[1:] or ["fixed"]
    m = Measurement()
    lines = verdicts(m, rest[0]) if command == "verdicts" else COMMANDS[command](m)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
