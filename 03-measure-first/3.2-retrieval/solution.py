"""Solution 3.2: Hit@1, Hit@3 and Hit@5 side by side, per kind."""
import json
from collections import defaultdict

import numpy as np

from load import load
from measure import TEST_SET, hit, ranking

LIMITS = (1, 3, 5)


def main():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")

    def embed(texts):
        return model.encode(texts, normalize_embeddings=True)

    chunks = load()
    vectors = embed([f"{c.title}: {c.text}" for c in chunks])
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]

    per_kind = defaultdict(list)
    for q in questions:
        if not q["sources"]:
            continue
        ranked = ranking(q["question"], chunks, vectors, embed)
        scores = [hit(ranked, set(q["sources"]), k) for k in LIMITS]
        per_kind[q["kind"]].append(scores)
        per_kind["total"].append(scores)

    print(f"{'Kind':<13}" + "".join(f"{'Hit@' + str(k):>8}" for k in LIMITS))
    for kind in ["direct", "rephrased", "identifier", "multiple", "everyday", "total"]:
        means = np.array(per_kind[kind]).mean(axis=0)
        print(f"{kind:<13}" + "".join(f"{m:>8.2f}" for m in means))


if __name__ == "__main__":
    main()
