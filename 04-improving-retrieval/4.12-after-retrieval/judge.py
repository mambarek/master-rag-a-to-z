"""Lesson 4.12: a larger model judges the answers.

Per answer the judge gets the question, the evidence sentence, excerpts from the laws and
the answer. The excerpts are the same for all conditions of a question, sorted and without
the numbers of the assistant: so from condition to condition only the answer changes.

Included: judgements.jsonl, generated automatically with a larger local model and not
checked by hand. A judge errs too: read the cases (compare.py cases).

Usage:
  JUDGE_MODEL=<model> uv run python judge.py judge   # a file of its own per judge
JUDGE_BASE_URL, JUDGE_API_KEY and JUDGE_EXTRA_BODY are optional; what is missing comes from
LLM_*. Before judging, judge checks whether the judge reads the longest message whole.
Measure your own judgements: JUDGEMENTS=judgements_<judge>.jsonl uv run python compare.py
judgements
"""
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

import after_retrieval as A  # lies next to it; appends the folders from 4.10 and 4.9

HERE = Path(__file__).resolve().parent
INCLUDED = HERE / "judgements.jsonl"
MAX_TOKENS = 300
ANEW = ("Judge: JUDGE_MODEL=<model> uv run python judge.py judge\n"
        "Your own answers with it: write ANSWERS=<file> in front of both commands.")

# The instructions for the judge, word for word as in the trials.
INSTRUCTIONS = (
    "You check the answer of an assistant to a question about British employment law. "
    "You get the question,\n"
    "the sentence from the law that holds the answer (evidence), excerpts from the laws "
    "and the answer. The assistant\n"
    "had part of these excerpts, in a different order; you ignore source numbers in its "
    "answer.\n"
    "Judge like this:\n"
    "- correct: The answer gives the core statement of the evidence on the question "
    "correctly. Other words are fine, and so\n"
    "  are additional details if they stand like that in the excerpts and apply to the "
    "case of the question.\n"
    "- partly: The core statement is there, but an important condition, period or "
    "number is missing or inexact, or the\n"
    "  answer adds a statement that is not in the excerpts or applies to another case.\n"
    "- wrong: The answer contradicts the evidence or does not answer the question.\n"
    "- no answer: The assistant says that the answer is not in the sources or that it "
    "does not know it.\n"
    "Answer only with JSON: {\"reasoning\": \"one short sentence\", \"grade\": "
    "\"correct\" | \"partly\" | \"wrong\" | \"no answer\"}")
GRADES = ("correct", "partly", "wrong", "no answer")


class Judgement(BaseModel):
    """What the judge is to return. First the reasoning, then the grade: so the model first
    writes what it sees and decides afterwards."""
    reasoning: str = ""
    grade: Literal["correct", "partly", "wrong", "no answer"]


# A JSON schema for servers that know it. A server that does not still answers; we check
# the answer ourselves afterwards.
FORMAT = {"type": "json_schema",
          "json_schema": {"name": "judgement", "schema": Judgement.model_json_schema()}}

# Which chunks the judge sees as excerpts: per trial the same for all conditions.
TEMPLATE = {c: ("large front",) for c in A.EXPERIMENT if "small" not in c} | {
    c: ("small front", "small dissimilar") for c in A.EXPERIMENT if "small" in c} | {
    c: ("best first",) for c in A.SEARCH}


def excerpts(answers: dict, condition: str, line: int) -> list[str]:
    """The excerpts for an answer: the chunks of the template of the same question, sorted
    and without duplicates. The numbers the assistant saw are missing."""
    chunks = set()
    for c in TEMPLATE[condition]:
        chunks.update(answers[c, line].get("sources", []))
    return sorted(chunks)


def message(question: str, evidence: str, excerpts_: list[str], answer: str) -> str:
    return (f"Question: {question}\nEvidence: {evidence}\n\nExcerpts from the laws:\n\n"
            + "\n\n".join(excerpts_) + f"\n\nAnswer of the assistant: {answer}")


def grade(client, model: str, extra: dict, text: str, attempts=2) -> tuple[str, str]:
    """A grade with reasoning. We look for the JSON in the text and check it with Pydantic;
    if it is invalid, we ask again. After two failed attempts: "unreadable"."""
    raw = ""
    for _ in range(attempts):
        r = client.chat.completions.create(
            model=model, temperature=0, max_tokens=MAX_TOKENS, extra_body=extra,
            response_format=FORMAT,
            messages=[{"role": "system", "content": INSTRUCTIONS},
                      {"role": "user", "content": text}])
        raw = (r.choices[0].message.content or "").strip()
        without = re.sub(r"<think>.*?(</think>|$)", "", raw, flags=re.S)  # if it thinks
        m = re.search(r"\{.*\}", without, flags=re.S)
        if m:
            try:
                j = Judgement.model_validate_json(m.group(0))
                return j.grade, j.reasoning
            except ValidationError:
                pass
    return "unreadable", raw[:200]


def reads_whole(client, model: str, extra: dict, text: str) -> bool:
    """Does the server read the whole text? Some servers (Ollama) cut silently when a
    prompt does not fit their window. We send a quarter, half and the whole text and
    compare how much the tokens of the server grow: if they hardly grow from half to whole,
    it was cut. Every sample starts differently, so that no cache counts. If the server
    names no tokens, we cannot check: then yes."""
    points = []
    for i, divisor in enumerate((4, 2, 1), 1):
        content = f"Sample {i}\n{text[:len(text) // divisor]}"
        r = client.chat.completions.create(
            model=model, temperature=0, max_tokens=1, extra_body=extra,
            messages=[{"role": "user", "content": content}])
        if r.usage is None:
            return True
        points.append((A.U.tokens_of_text(content), r.usage.prompt_tokens))
    (e1, s1), (e2, s2), (e3, s3) = points
    if e2 <= e1 or e3 <= e2:
        return True  # too short to measure anything
    before, after = (s2 - s1) / (e2 - e1), (s3 - s2) / (e3 - e2)
    return before > 0 and after >= 0.8 * before


def check_window(client, model: str, extra: dict, answers: dict, questions: list[dict]):
    """Before judging: does the judge read the longest message with the instructions
    whole? Otherwise stop, rather than silently collecting grades on half excerpts."""
    longest = ""
    for (c, no), a in answers.items():
        if "missing" not in a:
            q = questions[no - 1]
            text = message(q["question"], q["evidence"], excerpts(answers, c, no),
                           a["answer"])
            longest = max(longest, text, key=len)
    if not reads_whole(client, model, extra, INSTRUCTIONS + "\n\n" + longest):
        raise SystemExit(
            "The judge does not read the longest message whole: its window is too\n"
            "small, and the server cuts silently. Please make the window larger, with\n"
            "Ollama for example OLLAMA_CONTEXT_LENGTH=8192 ollama serve (see\n"
            ".env.example), or take a model with a larger window.")


def judge_model():
    """Client, model and extras of the judge. JUDGE_MODEL must be set: the judge should not
    be the model that wrote the answers."""
    from openai import OpenAI

    load_dotenv()
    model = os.getenv("JUDGE_MODEL")
    if not model:
        raise SystemExit("JUDGE_MODEL is missing: the judge should be another, larger "
                         "model.\nPlease put it into .env (README) or in front of the "
                         "command.")
    url = os.getenv("JUDGE_BASE_URL") or os.getenv("LLM_BASE_URL")
    if not url:
        raise SystemExit("JUDGE_BASE_URL or LLM_BASE_URL is missing (README).")
    key = os.getenv("JUDGE_API_KEY") or os.getenv("LLM_API_KEY") or "local"
    extra = os.getenv("JUDGE_EXTRA_BODY") or os.getenv("LLM_EXTRA_BODY") or "{}"
    extra = json.loads(extra)
    return OpenAI(base_url=url, api_key=key), model, extra


# ---------- File ----------
def file_name(judge: str) -> str:
    """"default_model" → "judgements_default_model.jsonl": a file of its own per judge."""
    return "judgements_" + re.sub(r"[^A-Za-z0-9._]+", "-", judge).strip("-") + ".jsonl"


def file() -> Path:
    """The included file or the one from the environment variable JUDGEMENTS."""
    if "JUDGEMENTS" not in os.environ:
        if not INCLUDED.exists():
            raise SystemExit(f"{INCLUDED.name} is missing.\n{ANEW}")
        return INCLUDED
    path = HERE / os.environ["JUDGEMENTS"]  # an absolute path stays as it is
    if not path.exists():
        raise SystemExit(f"JUDGEMENTS={os.environ['JUDGEMENTS']}: file not found "
                         f"in {HERE.name}.")
    return path


def _read(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def read_judgements(path: Path, answers: dict) -> dict[tuple[str, int], dict]:
    """(condition, line) → judgement, for every answer exactly the judgement on this text
    (the last fitting line). If one is missing, say because the answers were generated
    anew: stop with file, line and condition, rather than count wrong judgements."""
    fitting = {}
    for e in _read(path):
        a = answers.get((e.get("condition"), e.get("line")))
        if a is not None and "missing" not in a and e.get("answer") == a["answer"]:
            fitting[e["condition"], e["line"]] = e
    for (c, no), a in answers.items():
        if "missing" not in a and (c, no) not in fitting:
            raise SystemExit(f"{path.name}, line {no} in the test set, {c}:\nThere is no "
                             f"judgement on this answer (the answer is new).\n{ANEW}")
    judges = sorted({str(e.get("judge")) for e in fitting.values()})
    if len(judges) > 1:
        raise SystemExit(f"{path.name}: judgements of more than one judge "
                         f"({', '.join(judges)}).\n{ANEW}")
    return fitting


def judge(answers: dict, questions: list[dict], client, model: str, extra: dict,
          target: Path, output=print) -> int:
    """All judgements into target, line by line; goes on after an interruption and judges
    anew if an answer has changed. Placeholders get no judgement."""
    done = set()
    if target.exists():
        for e in _read(target):
            if e["judge"] != model:
                raise SystemExit(f"{target.name} holds judgements of {e['judge']},\n"
                                 f"not of {model}. Please take a file of its own.")
            done.add((e["condition"], e["line"], e["answer"]))
    new = 0
    with target.open("a", encoding="utf-8") as out:
        for k, c in enumerate(A.CONDITIONS, 1):
            for no, q in enumerate(questions, 1):
                a = answers[c, no]
                if "missing" in a or (c, no, a["answer"]) in done:
                    continue
                chunks = excerpts(answers, c, no)
                g, reasoning = grade(client, model, extra,
                                     message(q["question"], q["evidence"], chunks,
                                             a["answer"]))
                out.write(json.dumps({
                    "condition": c, "line": no, "judge": model, "grade": g,
                    "reasoning": reasoning, "excerpts": len(chunks),
                    "answer": a["answer"], "created": date.today().isoformat()},
                    ensure_ascii=False) + "\n")
                out.flush()  # straight to the operating system: a stop loses nothing
                new += 1
            output(f"\r{k:>2}/{len(A.CONDITIONS)} conditions, last {c:20}", end="",
                   flush=True)
    return new


def after_judging(new: int, name: str, answers: str | None) -> list[str]:
    """The next command, with the same answer file if it is one of your own."""
    front = f"ANSWERS={answers} " if answers else ""
    return [f"{new} judgements new in {name}", "Measure:", f"  {front}JUDGEMENTS={name} \\",
            "    uv run python compare.py judgements"]


def main():
    if sys.argv[1:] == ["judge"]:
        client, model, extra = judge_model()
        questions = A.test_set()
        answers = A.read_answers(A.file(), questions)
        check_window(client, model, extra, answers, questions)
        target = HERE / file_name(model)
        new = judge(answers, questions, client, model, extra, target)
        print("\n" + "\n".join(after_judging(new, target.name, os.getenv("ANSWERS"))))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
