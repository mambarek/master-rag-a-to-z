"""New in 6.6: do the vectors in the cache reveal who a question was about?

The attacker only has the vectors (without text), the public model and a list of possible
names, such as the company's phone directory. They embed every name and look for the most
similar ones for each vector.

    uv run python vector_leak.py              the vectors in the answer cache
    uv run python vector_leak.py --measure    on all test questions with a full name
"""
import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SETS = [HERE / "personal_data_dev.jsonl", HERE / "personal_data_test_set.jsonl"]
COLLECTION = "answer_cache"
WORD = r"[A-ZÇŞ][^\W\d_]+"  # a capital letter, then letters of any alphabet
FULL = re.compile(rf"^{WORD} {WORD}$")  # first name and surname


def questions_with_names(paths):
    """Questions with at least one full name, together with the names."""
    questions = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            names = [i["text"] for i in row["items"]
                     if i["kind"] == "NAME" and FULL.match(i["text"])]
            if names:
                questions.append((row["question"], names))
    return questions


def name_list(questions):
    """The "phone directory": every first name with every surname from the test sets."""
    pairs = [n.split() for _, names in questions for n in names]
    first_names = {f for f, _ in pairs}
    surnames = {s for _, s in pairs}
    return sorted(f"{f} {s}" for f in first_names for s in surnames)


def most_similar(vector, names, matrix, n=3):
    """The n names with the highest cosine similarity (all vectors normalized)."""
    scores = matrix @ vector
    return [(names[i], float(scores[i])) for i in np.argsort(-scores)[:n]]


def vectors_from_cache(client):
    """Only the vectors, without payload: as if someone had got only them."""
    vectors, offset = [], None
    while True:
        points, offset = client.scroll(COLLECTION, limit=256, offset=offset,
                                       with_payload=False, with_vectors=True)
        vectors += [p.vector for p in points]
        if offset is None:
            return vectors


def measure(model, questions, names, without_names):
    matrix = model.encode(names, normalize_embeddings=True)
    leaked = model.encode([q for q, _ in questions], normalize_embeddings=True)
    first = top5 = surname_ahead = 0
    best_with = []
    for vector, (_, true) in zip(leaked, questions):
        ranked = [n for n, _ in most_similar(vector, names, matrix, n=len(names))]
        best_with.append(float(max(matrix @ vector)))
        first += ranked[0] in true
        top5 += any(n in ranked[:5] for n in true)
        without = [n for n in ranked if n not in true]  # the true name missing from the list
        surname_ahead += without[0].split()[-1] in {n.split()[-1] for n in true}
    others = model.encode(without_names, normalize_embeddings=True)
    best_without = [float(max(matrix @ v)) for v in others]
    return {"first": first, "top5": top5, "surname_ahead": surname_ahead,
            "median_with": statistics.median(best_with),
            "median_without": statistics.median(best_without)}


def main():
    from sentence_transformers import SentenceTransformer

    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    questions = questions_with_names(SETS)
    names = name_list(questions)
    model = SentenceTransformer("BAAI/bge-m3")
    if args.measure:
        test_set = (HERE / "test_set.jsonl").read_text(encoding="utf-8").splitlines()
        without = [json.loads(line)["question"] for line in test_set]
        r = measure(model, questions, names, without)
        n = len(questions)
        print(f"{n} questions with a full name, list of {len(names):,} names")
        print(f"name in first place:                  {r['first']} of {n}")
        print(f"among the first 5:                    {r['top5']} of {n}")
        print(f"without the true name, surname ahead: {r['surname_ahead']} of {n}")
        print(f"best similarity, median:              with names {r['median_with']:.2f}, "
              f"without names {r['median_without']:.2f}")
        return
    from index import connect

    matrix = model.encode(names, normalize_embeddings=True)
    vectors = vectors_from_cache(connect())
    print(f"{len(vectors)} vectors in the cache, list of {len(names):,} names")
    for i, vector in enumerate(vectors, 1):
        top = most_similar(np.array(vector), names, matrix)
        print(f"Vector {i}: " + ", ".join(f"{n} {s:.2f}" for n, s in top))


if __name__ == "__main__":
    main()
