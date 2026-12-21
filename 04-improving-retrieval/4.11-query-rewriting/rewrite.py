"""Lesson 4.11: let a language model rewrite the question before the search.

Six prompts: rewrite (neutral or with the words of a law), three versions, a preliminary
answer (detailed or short in the style of a law) and a more general question.

Included: rewrites.jsonl with all six rewrites of the 64 questions from the test set of 4.9,
generated automatically on 21 December 2026 with qwen3:8b through Ollama and not checked by
hand. The texts may be wrong; they serve only the search. Every line remembers its question
and an identifier of its prompt: if one no longer fits, read_rewrites() stops with a hint.

Usage:
  uv run python rewrite.py show rewrite       # lines 1, 21, 37 live, writes nothing
  uv run python rewrite.py file 37 hyde       # one rewrite from rewrites.jsonl
  uv run python rewrite.py generate           # all, a file of its own per model (LLM_*)
Kinds: rewrite, law_words, multiple, hyde, hyde_short, stepback
Measure your own file: REWRITES=rewrites_<model>.jsonl uv run python compare.py hyde
"""
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
# As in 4.10: Python looks for modules in the folders of sys.path. We append the folder
# from 4.10 at the end; units.py then appends the one from 4.9.
sys.path.append(str(HERE.parent / "4.10-more-context"))
import context_sentences as K  # noqa: E402  (language_model() and blocks() from 4.10)
import units as U  # noqa: E402
from measure import read_test_set  # noqa: E402  (from 4.9)

INCLUDED = HERE / "rewrites.jsonl"
SHOW = (1, 21, 37)  # lines in the test set for the live run
MAX_TOKENS = 1000  # without a limit one call wrote for over ten minutes
TIMEOUT = 300  # seconds per call

SYSTEM = "You help with searching British employment laws."
PROMPTS = {
    # rewrite, as in the original paper on rewriting: for a search engine
    "rewrite": "Rewrite the question as a short query for a search engine. Answer only "
               "with the query.\n\nQuestion: {question}",
    # our idea: ask for the words of the law straight away
    "law_words": "Rewrite the question as a short query, with the words that a British "
                 "law would use for it. Answer only with the query.\n\nQuestion: "
                 "{question}",
    # three versions for multi-query and RAG fusion
    "multiple": "Write three different versions of the question, so that a search in "
                "British laws finds the right passage. One version per line, without "
                "numbers and without any other text.\n\nQuestion: {question}",
    # HyDE detailed: after the default prompt of LlamaIndex
    "hyde": "Write a passage that answers the question. Include as many key details as "
            "possible. Answer only with the passage.\n\nQuestion: {question}",
    # HyDE short: our first idea, a passage in the style of a law
    "hyde_short": "Write a short passage as it could stand in a British law and that "
                  "answers the question: two to three sentences in the style of a law, "
                  "without a section number. Answer only with the passage.\n\nQuestion: "
                  "{question}",
    # step-back after the pattern of the original paper: the restriction goes, the subject
    # stays
    "stepback": "Take a step back: rephrase the question as a more general question that "
                "is easier to answer. Leave out restrictions such as numbers, periods or "
                "persons, but keep the subject. Answer only with the more general "
                "question.\n\nExamples\nQuestion: Can I drive a car on my own at 17?\n"
                "More general question: At what age can you drive a car on your own?\n"
                "Question: How much does a passport cost for a child under 16?\nMore "
                "general question: How much does a passport cost?\n\nQuestion: "
                "{question}",
}
# generate writes a file of its own per model; it is measured only with REWRITES=…
MEASURE = "REWRITES={} uv run python compare.py hyde"
ANEW = ("Generate anew: uv run python rewrite.py generate\n"
        "Then measure: " + MEASURE.format("rewrites_<model>.jsonl"))


def load(path: Path, name: str):
    """Loads a file as a module under a name of its own. That way compare.py from 4.10
    does not get mixed up with our compare.py."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def versions(text: str, n: int = 3) -> list[str]:
    """The versions from the answer: one per line, numbers and bullets removed, empty lines
    removed, at most n."""
    lines = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", x).strip() for x in text.splitlines()]
    return [x for x in lines if x][:n]


def template(kind: str) -> str:
    """Identifier of the prompt: if the text changes, the identifier changes."""
    return hashlib.sha256((SYSTEM + PROMPTS[kind]).encode("utf-8")).hexdigest()[:12]


def test_set() -> list[dict]:
    return read_test_set(U.read_laws())


# ---------- File ----------
def file_name(model: str) -> str:
    """"qwen3:8b" → "rewrites_qwen3-8b.jsonl": a file of its own per model."""
    return "rewrites_" + re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-") + ".jsonl"


def file() -> Path:
    """The included file or the one from the environment variable REWRITES."""
    if "REWRITES" not in os.environ:
        if not INCLUDED.exists():
            raise SystemExit(f"{INCLUDED.name} is missing.\n{ANEW}")
        return INCLUDED
    path = HERE / os.environ["REWRITES"]  # an absolute path stays as it is
    if not path.exists():
        raise SystemExit(f"REWRITES={os.environ['REWRITES']}: file not found "
                         f"in {HERE.name}.")
    return path


def read_rewrites(path: Path, questions: list[dict]) -> dict[int, dict[str, dict]]:
    """Line in the test set (from 1) → kind → entry. Per question and kind the last line of
    the file counts. Stops if a question or a prompt no longer fits or something is
    missing."""
    last = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            x = json.loads(line)
            if x["kind"] in PROMPTS:
                last[x["line"], x["kind"]] = x
    for (no, kind), x in last.items():
        place = f"{path.name}, line {no} in the test set, {kind}"
        if not 1 <= no <= len(questions) or x["question"] != questions[no - 1]["question"]:
            raise SystemExit(f"{place}:\nThe question no longer fits the test set.\n{ANEW}")
        if x.get("template") != template(kind):
            raise SystemExit(f"{place}:\nThe prompt has changed.\n{ANEW}")
    for no in range(1, len(questions) + 1):
        for kind in PROMPTS:
            if (no, kind) not in last:
                raise SystemExit(f"{path.name}, line {no} in the test set, {kind}:\n"
                                 f"The rewrite is missing.\n{ANEW}")
    return {no: {kind: last[no, kind] for kind in PROMPTS}
            for no in range(1, len(questions) + 1)}


# ---------- Language model ----------
def rewrite(question: str, kind: str, client, model: str, extra: dict) -> dict:
    """One call: the rewrite with tokens, seconds and whether it stopped at MAX_TOKENS."""
    start = time.time()
    answer = client.chat.completions.create(
        model=model, temperature=0, max_tokens=MAX_TOKENS, timeout=TIMEOUT,
        extra_body=extra,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": PROMPTS[kind].format(question=question)}])
    choice = answer.choices[0]
    # in case the model thinks: the thinking goes, even if it did not finish
    text = re.sub(r"<think>.*?(</think>|$)", "", choice.message.content or "", flags=re.S)
    if not text.strip():
        raise RuntimeError(f"Empty answer from {model}. Is it thinking?\n"
                           "Then set LLM_EXTRA_BODY in .env (README).")
    return {"text": text.strip(), "prompt_tokens": answer.usage.prompt_tokens,
            "completion_tokens": answer.usage.completion_tokens,
            "seconds": round(time.time() - start, 2),
            "cut_off": choice.finish_reason == "length"}


def generate(questions: list[dict], client, model: str, extra: dict, target: Path,
             output=print) -> int:
    """All rewrites into target, line by line. After an interruption it goes on with the
    missing ones, and with those whose question or prompt has changed. Rewrites of another
    model are never mixed in."""
    done = set()
    if target.exists():
        for x in map(json.loads, target.read_text(encoding="utf-8").splitlines()):
            if x["model"] != model:
                raise SystemExit(f"{target.name} holds rewrites of {x['model']},\n"
                                 f"not of {model}. Please take a file of its own.")
            no, kind = x["line"], x["kind"]
            if (kind in PROMPTS and x.get("template") == template(kind)
                    and no <= len(questions)
                    and x["question"] == questions[no - 1]["question"]):
                done.add((no, kind))
    new = 0
    with target.open("a", encoding="utf-8") as out:
        for no, q in enumerate(questions, 1):
            for kind in PROMPTS:
                if (no, kind) in done:
                    continue
                x = rewrite(q["question"], kind, client, model, extra)
                out.write(json.dumps({"line": no, "kind": kind, "question": q["question"],
                                      "model": model, "created": date.today().isoformat(),
                                      "template": template(kind), **x}) + "\n")
                out.flush()  # straight to the operating system: a stop loses nothing
                new += 1
            output(f"\r{no:>2}/{len(questions)} questions", end="", flush=True)
    return new


# ---------- Commands ----------
def as_line(kind: str, text: str) -> str:
    """The rewrite in one line; the versions separated by "·"."""
    return " · ".join(versions(text)) if kind == "multiple" else " ".join(text.split())


def command_show(questions: list[dict], kind: str, client, model: str,
                 extra: dict) -> list[str]:
    """Three questions rewritten live; writes nothing."""
    lines, seconds = [], []
    for no in SHOW:
        x = rewrite(questions[no - 1]["question"], kind, client, model, extra)
        seconds.append(x["seconds"])
        lines += [U.shorten(f"Line {no}: {questions[no - 1]['question']}"),
                  U.shorten(f"  → {as_line(kind, x['text'])}")]
    mean = sum(seconds) / len(seconds)
    head = f"{kind}, live with {model}, on average {mean:.1f} s per call:"
    return [U.shorten(head)] + lines


def command_file(rewrites: dict, questions: list[dict], line: int, kind: str) -> list[str]:
    """One rewrite from the file; long texts shortened ("…")."""
    x = rewrites[line][kind]
    limit = ", cut off at the limit" if x["cut_off"] else ""
    head = [U.shorten(f"Line {line}: {questions[line - 1]['question']}"),
            U.shorten(f"{kind} by {x['model']} ({x['prompt_tokens']} + "
                      f"{x['completion_tokens']} tokens, {x['seconds']:.1f} s{limit}):")]
    parts = versions(x["text"]) if kind == "multiple" else [" ".join(x["text"].split())]
    return head + K.blocks(parts, at_most=6)


def main():
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "show" and a[1] in PROMPTS:
        print("\n".join(command_show(test_set(), a[1], *K.language_model())))
    elif len(a) == 3 and a[0] == "file" and a[1].isdigit() and a[2] in PROMPTS:
        questions = test_set()
        if not 1 <= int(a[1]) <= len(questions):
            raise SystemExit(f"Line 1 to {len(questions)}")
        rewrites = read_rewrites(file(), questions)
        print("\n".join(command_file(rewrites, questions, int(a[1]), a[2])))
    elif a == ["generate"]:
        client, model, extra = K.language_model()
        target = HERE / file_name(model)
        new = generate(test_set(), client, model, extra, target)
        print(f"\n{new} rewrites new in {target.name}\nMeasure: "
              f"{MEASURE.format(target.name)}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
