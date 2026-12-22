"""Solution 10.2, task 3: measure the assistant's search on your own test set, as in 3.2.
It searches as the assistant does, with hybrid search and reranker, still without CRAG.

Runs in your copy of this folder with the law (solution.md, part 3), not here:

    uv run python solution.py solution_leave_questions.jsonl
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from assistant import K, Assistant, key


def ranking(assistant, question):
    """The chunks in the reranker's order, as file#regulation. The model gets the first
    K."""
    o = assistant.order(question)
    return [key(assistant.search.chunks[i]) for i in o.reranker]


def hit(ranked, gold, k=K):
    """1 if a correct chunk is among the first k, that is, in the prompt."""
    return float(any(s in gold for s in ranked[:k]))


def mrr(ranked, gold):
    """Reciprocal rank of the first correct chunk, as in 3.2."""
    return next((1 / rank for rank, s in enumerate(ranked, 1) if s in gold), 0.0)


def main():
    path = Path(sys.argv[1])
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    questions = [q for q in questions if q["sources"]]  # "not in it": the answer comes later
    assistant = Assistant()
    per_kind = defaultdict(list)
    for q in questions:
        ranked, gold = ranking(assistant, q["question"]), set(q["sources"])
        scores = (hit(ranked, gold), mrr(ranked, gold))
        per_kind[q["kind"]].append(scores)
        per_kind["total"].append(scores)
        if scores[1] < 1:
            print(f"{scores[1]:.2f}  {q['question']}\n      expected {sorted(gold)}\n"
                  f"      found    {ranked[:K]}")
    print(f"\n{'Kind':<13} {'Questions':>9} {'Hit@' + str(K):>7} {'MRR':>6}")
    for kind, s in per_kind.items():
        s = np.array(s)
        print(f"{kind:<13} {len(s):>9} {s[:, 0].mean():>7.2f} {s[:, 1].mean():>6.2f}")


if __name__ == "__main__":
    main()
