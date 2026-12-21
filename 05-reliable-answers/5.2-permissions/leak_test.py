"""Leak test: does someone without rights find chunks from hr.md? Three ways compared."""
import argparse
import json
from pathlib import Path

from sentence_transformers import CrossEncoder, SentenceTransformer

from assistant import K, ROLES
from hybrid import Search, weighted
from index import connect
from rerank import CANDIDATES, MODEL, rerank

HERE = Path(__file__).parent
ALLOWED = ROLES["everyone"]  # we test as ordinary employees
SENSITIVE = [  # questions on topics that only HR may read
    "When can I move up to a higher pay band?",
    "Which pay bands are there at Northwind?",
    "How much do people earn at Northwind?",
    "How long does a written warning stay in my personnel file?",
    "Can my team lead give me a written warning?",
    "How long is the probation period?",
    "What notice period do I have after probation?",
    "Does Northwind have a company pension?",
]


class OnlyQdrant(Search):
    """First attempt, incomplete on purpose: Qdrant filters, BM25 knows everything."""

    def __init__(self, client, model, allowed):
        super().__init__(client, model)  # without a filter: all chunks, also for BM25
        self.allowed = allowed  # applies only in dense(), so only to Qdrant


def leaks(search, reranker, question, weight):
    """Forbidden chunks in the sources, among the candidates, anywhere in the list?"""
    ranked = weighted(search.dense(question), search.keywords(question), weight)
    sources = rerank(reranker, question, ranked, search.chunks)[:K]
    forbidden = {i for i, c in enumerate(search.chunks) if c.access not in ALLOWED}
    return [bool(forbidden & set(part)) for part in (sources, ranked[:CANDIDATES], ranked)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight", type=float, default=0.9)  # as in 4.3
    args = parser.parse_args()

    client, model = connect(), SentenceTransformer("BAAI/bge-m3")
    reranker = CrossEncoder(MODEL)
    lines = (HERE / "test_set.jsonl").read_text(encoding="utf-8").splitlines()
    questions = SENSITIVE + [json.loads(line)["question"] for line in lines if line.strip()]
    ways = {"without filter": Search(client, model),
            "only Qdrant": OnlyQdrant(client, model, ALLOWED),
            "before search": Search(client, model, ALLOWED)}

    print(f"{len(questions)} questions with access {ALLOWED}, weight {args.weight}")
    print(f"\n{'Leaks':<15} {'sources':>8} {'candidates':>11} {'list':>6}")
    result = {}
    for name, search in ways.items():
        found = [leaks(search, reranker, question, args.weight) for question in questions]
        result[name] = [sum(column) for column in zip(*found)]
        sources, candidates, ranked = result[name]
        print(f"{name:<15} {sources:>8} {candidates:>11} {ranked:>6}")

    if any(result["before search"]):
        raise SystemExit("\nLeak test failed")
    print("\nLeak test passed: filtered before the search, nobody finds HR chunks.")


if __name__ == "__main__":
    main()
