"""The quality gate from 6.3. New in 6.5: keywords only count as whole words.

Once:                 uv run python gate.py --reference  saves today's state
With every change:    uv run python gate.py --quick      only the search, without a language model
Before shipping:      uv run python gate.py              search and answers, takes longer

New in 6.7: --run run.json saves everything per question for debugging.py; --compare
old.json new.json counts which checks are better, worse or the same (without a model);
--reference --run run.json saves both from one pass.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from assistant import NOT_THERE, Assistant, candidates, key, numbered, place, supported
from tracing import Trace

HERE = Path(__file__).parent
TEST_SET = HERE / "test_set.jsonl"
REFERENCE = HERE / "reference.json"  # your state with your model, so not in the repository
CHECKS = ("search", "answer")
NOT_IN_VIEW = {64}  # New in 6.7: in the video we show this question only as a number


def contains(text, word):
    """New in 6.5: is the keyword in the text as a whole word? "IT" is inside "with",
    but does not count there. Upper or lower case does not matter."""
    pattern = rf"(?<!\w){re.escape(word)}(?!\w)"  # no letter before and after
    return re.search(pattern, text, re.IGNORECASE) is not None


def check(assistant, case, thorough, full=False):
    """One test case. search: is a right source among the chunks?
    answer: are all keywords in it? Without a source: "That is not in the handbook."
    New in 6.7: full also saves what debugging needs (only with thorough)."""
    start = time.perf_counter()
    o = assistant.order(case["question"])
    chunks = [assistant.search.chunks[i] for i in o.selection]
    found = [key(c) for c in chunks]
    result = {"found": found}
    if case["sources"]:  # without a source there is nothing to find
        result["search"] = bool(set(found) & set(case["sources"]))
    if thorough:  # only here do we ask the language model
        sources = numbered(chunks)
        trace = Trace()  # New in 6.7: the tokens are in the trace of this call
        text, a = assistant.decide(case["question"], sources, trace)
        if case["sources"]:
            result["answer"] = all(contains(text, k) for k in case["keywords"])
        else:
            result["answer"] = text == NOT_THERE
        result["text"] = text
        if full:
            every = assistant.search.chunks
            model = next(s["data"] for s in trace.spans if s["name"] == "model")
            result.update(
                evidence=a.evidence, in_handbook=a.in_handbook,
                supported=supported(a.evidence, sources),
                usage=None if model["prompt_tokens"] is None else {
                    "prompt_tokens": model["prompt_tokens"],
                    "completion_tokens": model["completion_tokens"]},
                prompt_chars=sum(len(m["content"]) for m in  # Ollama cuts silently
                                 assistant.parameters(case["question"], sources)["messages"]),
                duration_s=round(time.perf_counter() - start, 2),
                candidates=candidates(o, every),
                source_places={s: [place(o, i) for i, c in enumerate(every)
                                   if key(c) == s] for s in case["sources"]})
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


def compare_runs(old, new):
    """New in 6.7: per question and check that are in both runs: better, worse or the
    same. That way you see what a change brings and what it costs."""
    result = {"better": [], "worse": [], "same": 0}
    for question in old.keys() & new.keys():
        for name in CHECKS:
            if name not in old[question] or name not in new[question]:
                continue
            before, now = old[question][name], new[question][name]
            if before == now:
                result["same"] += 1
            else:
                result["better" if now else "worse"].append((question, name))
    for group in ("better", "worse"):
        result[group].sort()
    return result


def load_cases():
    lines = TEST_SET.read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines if x.strip()]


def shown(question, cases):
    """New in 6.7: the question as it appears in the terminal (some only as a number)."""
    numbers = {c["question"]: n for n, c in enumerate(cases, 1)}
    n = numbers.get(question)
    return f"Question {n}" if n in NOT_IN_VIEW else question


def shorten(line, width=86):
    """New in 6.7: a line at most 86 characters wide, otherwise cut with "…"."""
    return line if len(line) <= width else line[:width - 1] + "…"


def show_comparison(old, new, cases):
    """New in 6.7: compare two saved runs, without a model."""
    read = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))  # noqa: E731
    c = compare_runs(read(old), read(new))
    print(f"better {len(c['better'])} · worse {len(c['worse'])} · same {c['same']}")
    numbers = {case["question"]: n for n, case in enumerate(cases, 1)}
    for group in ("better", "worse"):
        for name in CHECKS:  # one heading per check, the numbers below it
            questions = sorted((numbers.get(q, 0), q) for q, x in c[group] if x == name)
            if questions:
                print(f"{group} ({name}):")
            for n, question in questions:
                print(shorten(f"  {n:>3}  {shown(question, cases)}"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="check only the search")
    parser.add_argument("--reference", action="store_true", help="save as the reference")
    parser.add_argument("--run", metavar="FILE", help="save everything per question")
    parser.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"),
                        help="compare two runs per question")
    args = parser.parse_args()
    cases = load_cases()
    if args.compare:  # New in 6.7: without a model
        show_comparison(*args.compare, cases)
        return
    if not (args.reference or args.run) and not REFERENCE.exists():
        raise SystemExit("Create a reference first: uv run python gate.py --reference")
    thorough = args.reference or args.run or not args.quick  # both stages

    assistant = Assistant()
    now = {}
    for n, case in enumerate(cases, 1):
        now[case["question"]] = check(assistant, case, thorough, full=bool(args.run))
        print(f"\r{n} of {len(cases)} questions checked", end="", flush=True)
    print()
    for name in CHECKS:
        values = [r[name] for r in now.values() if name in r]
        if values:
            print(f"{name}: {sum(values)} of {len(values)} passed")

    if args.run:  # New in 6.7: for debugging.py and --compare
        text = json.dumps(now, ensure_ascii=False, indent=1)
        Path(args.run).write_text(text, encoding="utf-8")
        print(f"Run saved: {args.run}")
        if not args.reference:  # with --reference both from one pass
            return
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
        print(f"{name}: {shown(question, cases)}")
        print(f"  before: {reference[question][field]}")
        print(f"  now:    {now[question][field]}")
    sys.exit(1)  # exit code 1 means: not passed


if __name__ == "__main__":
    main()
