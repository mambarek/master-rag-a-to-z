"""Old and new way on all test questions: how often refused, how often invented?"""
import json
import os
from collections import Counter
from pathlib import Path

from assistant import NOT_THERE, Assistant, numbered

HERE = Path(__file__).parent
NO_ANSWER = ["missing", "similar"]
RULES_OLD = """You answer questions about the handbook of Northwind Ltd.
Use only the sources. After every statement give the source number, for example [1].
If the answer is not in the sources, say: That is not in the handbook.
Answer in at most two short sentences."""


def old_way(client, question, sources):
    """As in 2.4: free text, the model decides alone."""
    answer = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": RULES_OLD},
                  {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"}],
        temperature=0,
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
    )
    return answer.choices[0].message.content.strip()


def main():
    assistant = Assistant()
    lines = (HERE / "test_set.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]

    errors = Counter()
    with (HERE / "answers.jsonl").open("w", encoding="utf-8") as file:
        for n, q in enumerate(questions, 1):
            chunks = assistant.find(q["question"])
            sources = numbered(chunks)
            old = old_way(assistant.client, q["question"], sources)
            new, a = assistant.decide(q["question"], sources)
            refused = {"old": "not in the handbook" in old.casefold(),
                       "new": new == NOT_THERE}
            for way in ("old", "new"):
                if q["kind"] in NO_ANSWER and not refused[way]:
                    errors[way, q["kind"]] += 1
                if q["kind"] not in NO_ANSWER and refused[way]:
                    errors[way, "refused"] += 1
            entry = q | {"found": [c.provenance for c in chunks], "old": old,
                         "new": new, "evidence": a.evidence, "in_handbook": a.in_handbook}
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"[{n}/{len(questions)}] {q['question'][:60]}", flush=True)

    count = Counter(q["kind"] for q in questions)
    with_answer = len(questions) - sum(count[kind] for kind in NO_ANSWER)
    print(f"\n{'Error':<22} {'Questions':>9} {'old':>5} {'new':>5}")
    print(f"{'refused':<22} {with_answer:>9} "
          f"{errors['old', 'refused']:>5} {errors['new', 'refused']:>5}")
    for kind in NO_ANSWER:
        print(f"{'invented (' + kind + ')':<22} {count[kind]:>9} "
              f"{errors['old', kind]:>5} {errors['new', kind]:>5}")


if __name__ == "__main__":
    main()
