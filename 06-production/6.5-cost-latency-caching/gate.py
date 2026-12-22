"""The quality gate from 6.3. New in 6.5: keywords only count as whole words.

Once:                 uv run python gate.py --reference  saves today's state
With every change:    uv run python gate.py --quick      only the search, without a language model
Before shipping:      uv run python gate.py              search and answers, takes longer
"""
import argparse
import json
import re
import sys
from pathlib import Path

from assistant import NOT_THERE, Assistant, numbered

HERE = Path(__file__).parent
TEST_SET = HERE / "test_set.jsonl"
REFERENCE = HERE / "reference.json"  # your state with your model, so not in the repository
CHECKS = ("search", "answer")


def contains(text, word):
    """New in 6.5: is the keyword in the text as a whole word? "IT" is inside "with",
    but does not count there. Upper or lower case does not matter."""
    pattern = rf"(?<!\w){re.escape(word)}(?!\w)"  # no letter before and after
    return re.search(pattern, text, re.IGNORECASE) is not None


def check(assistant, case, thorough):
    """One test case. search: is a right source among the chunks?
    answer: are all keywords in it? Without a source: "That is not in the handbook." """
    chunks = assistant.find(case["question"])
    found = [f"{c.source}#{c.sections[0]}" for c in chunks]
    result = {"found": found}
    if case["sources"]:  # without a source there is nothing to find
        result["search"] = bool(set(found) & set(case["sources"]))
    if thorough:  # only here do we ask the language model
        text, _ = assistant.decide(case["question"], numbered(chunks))
        if case["sources"]:
            result["answer"] = all(contains(text, k) for k in case["keywords"])
        else:
            result["answer"] = text == NOT_THERE
        result["text"] = text
    return result


def worse(reference, now):
    """What passed in the reference and does not now: pairs of question and check."""
    lost = []
    for question, result in now.items():
        before = reference.get(question, {})  # a new question is not in the reference yet
        for name in CHECKS:
            if before.get(name) and not result.get(name, True):
                lost.append((question, name))
    return lost


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="check only the search")
    parser.add_argument("--reference", action="store_true", help="save as the reference")
    args = parser.parse_args()
    if not args.reference and not REFERENCE.exists():
        raise SystemExit("Create a reference first: uv run python gate.py --reference")
    thorough = args.reference or not args.quick  # the reference needs both stages
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    cases = [json.loads(x) for x in lines if x.strip()]

    assistant = Assistant()
    now = {}
    for n, case in enumerate(cases, 1):
        now[case["question"]] = check(assistant, case, thorough)
        print(f"\r{n} of {len(cases)} questions checked", end="", flush=True)
    print()
    for name in CHECKS:
        values = [r[name] for r in now.values() if name in r]
        if values:
            print(f"{name}: {sum(values)} of {len(values)} passed")

    if args.reference:
        text = json.dumps(now, ensure_ascii=False, indent=1)
        REFERENCE.write_text(text, encoding="utf-8")
        print(f"Saved as the reference: {REFERENCE.name}")
        return
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    lost = worse(reference, now)
    if not lost:
        print("GREEN: nothing is worse than in the reference")
        return
    print(f"RED: {len(lost)} check{'' if len(lost) == 1 else 's'} worse than in the reference")
    for question, name in lost:
        field = "text" if name == "answer" else "found"
        print(f"{name}: {question}")
        print(f"  before: {reference[question][field]}")
        print(f"  now:    {now[question][field]}")
    sys.exit(1)  # exit code 1 means: not passed


if __name__ == "__main__":
    main()
