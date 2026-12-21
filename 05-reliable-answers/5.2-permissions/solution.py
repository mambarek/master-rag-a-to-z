"""Solution 5.2: the counter-check to the leak test, automatic."""
import json
from pathlib import Path

from sentence_transformers import CrossEncoder, SentenceTransformer

from assistant import K, ROLES
from hybrid import Search, weighted
from index import connect
from rerank import MODEL, rerank

HERE = Path(__file__).parent
EXPECTED = {  # sensitive question -> section in hr.md that answers it
    "When can I move up to a higher pay band?": "Pay Bands",
    "Which pay bands are there at Northwind?": "Pay Bands",
    "How long does a written warning stay in my personnel file?": "Written Warnings",
    "Can my team lead give me a written warning?": "Written Warnings",
    "How long is the probation period?": "Probation",
    "What notice period do I have after probation?": "Notice Periods",
}


def sources(search, reranker, question):
    """The three chunks the model would get to read."""
    ranked = weighted(search.dense(question), search.keywords(question))
    return [search.chunks[i] for i in rerank(reranker, question, ranked, search.chunks)[:K]]


def found(search, reranker):
    """For how many sensitive questions is the right section among the sources?"""
    return sum(
        any(c.source == "hr.md" and c.sections[0] == section
            for c in sources(search, reranker, question))
        for question, section in EXPECTED.items()
    )


def hit_at_1(search, reranker, questions):
    """Share of the questions where the first source is one of the right ones."""
    hits = 0
    for q in questions:
        first = sources(search, reranker, q["question"])[0]
        hits += f"{first.source}#{first.sections[0]}" in q["sources"]
    return hits / len(questions)


def main():
    client, model = connect(), SentenceTransformer("BAAI/bge-m3")
    reranker = CrossEncoder(MODEL)

    hr = found(Search(client, model, ROLES["hr"]), reranker)
    forgotten = found(Search(client, model, ROLES["everyone"]), reranker)  # too strict
    print(f"HR finds its section:                {hr} of {len(EXPECTED)}")
    print(f"With forgotten rights, too strict:   {forgotten} of {len(EXPECTED)}")

    lines = (HERE / "test_set.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [q for q in map(json.loads, filter(str.strip, lines)) if q["sources"]]
    without = hit_at_1(Search(client, model), reranker, questions)
    everyone = hit_at_1(Search(client, model, ROLES["everyone"]), reranker, questions)
    print(f"Hit@1 on {len(questions)} questions: without filter {without:.2f}, "
          f"role everyone {everyone:.2f}")

    if hr < len(EXPECTED) or everyone < without:
        raise SystemExit("\nCounter-check failed")
    print("\nCounter-check passed: whoever may, finds. Whoever may not, loses nothing.")


if __name__ == "__main__":
    main()
