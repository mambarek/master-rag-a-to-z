"""Grades the saved answers: a language model as judge, plus the keywords."""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

HERE = Path(__file__).parent
TASK = """You grade the answer of an assistant about the company handbook.
You get the question, the assistant's sources, a reference answer and the answer.
correct: Does every statement in the answer agree with the sources?
5 = everything right, 1 = the main statement is wrong or made up.
If the sources lack the necessary information, "That is not in the handbook" is correct.
Also check yes and no: does the start of the answer fit the rest?
complete: Does the answer contain everything important from the reference answer?
5 = everything there, 1 = the most important part is missing.
Write a short reasoning first, then the grades.
The grades must fit the reasoning."""


class Judgement(BaseModel):
    reasoning: str
    correct: int = Field(ge=1, le=5)
    complete: int = Field(ge=1, le=5)


def grade(client, e, attempts=2):
    message = (f"Question: {e['question']}\n\nSources:\n{e['context']}\n\n"
               f"Reference answer: {e['reference_answer']}\n\nAnswer: {e['answer']}")
    schema = {"name": "judgement", "schema": Judgement.model_json_schema()}
    for _ in range(attempts):
        text = client.chat.completions.create(
            model=os.environ["LLM_MODEL"],
            messages=[{"role": "system", "content": TASK},
                      {"role": "user", "content": message}],
            temperature=0,
            response_format={"type": "json_schema", "json_schema": schema},
            extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
        ).choices[0].message.content
        try:
            return Judgement.model_validate_json(text)
        except ValidationError as error:
            print("  invalid judgement, once more:", error.errors()[0]["msg"])
    raise RuntimeError("The judge gives no valid judgement")


def keywords(e):
    """Share of the keywords that appear word for word in the answer (no model)."""
    answer = e["answer"].casefold()
    if not e["keywords"]:
        return float("not in the handbook" in answer)
    return sum(k.casefold() in answer for k in e["keywords"]) / len(e["keywords"])


def main():
    load_dotenv()
    client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                    api_key=os.environ.get("LLM_API_KEY", "local"))
    target = HERE / (sys.argv[1] if len(sys.argv) > 1 else "judgements.jsonl")
    lines = (HERE / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines]

    per_kind = defaultdict(list)
    with target.open("w", encoding="utf-8") as file:
        for n, e in enumerate(entries, 1):
            j = grade(client, e)
            scores = (j.correct, j.complete, keywords(e))
            per_kind[e["kind"]].append(scores)
            per_kind["total"].append(scores)
            judgement = e | j.model_dump() | {"keyword_share": scores[2]}
            file.write(json.dumps(judgement, ensure_ascii=False) + "\n")
            print(f"[{n}/{len(entries)}] {j.correct} {j.complete}  {e['question'][:60]}")

    print(f"\n{'Kind':<13} {'Questions':>9} {'correct':>8} {'complete':>9} {'keywords':>9}")
    for kind in ["direct", "rephrased", "identifier", "multiple", "missing", "everyday",
                 "total"]:
        if per_kind[kind]:
            s = np.array(per_kind[kind])
            print(f"{kind:<13} {len(s):>9} {s[:, 0].mean():>8.2f} "
                  f"{s[:, 1].mean():>9.2f} {s[:, 2].mean():>9.2f}")


if __name__ == "__main__":
    main()
