"""New in 7.5: measuring four variants, several runs per variant.

uv run python measure.py run once --runs 3            the graph from 7.4, as before
uv run python measure.py run multi_step --runs 3      always the loop
uv run python measure.py run router --runs 3          the router decides
uv run python measure.py run without_index --runs 3   the agent without an index
uv run python measure.py compare once router          question by question, plus a bootstrap
"""
import argparse
import collections
import hashlib
import io
import json
import os
import sys
import time
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from assistant import NOT_THERE
from multi_step import HINT
from tracing import Trace

HERE = Path(__file__).parent
TEST_SET = HERE / "test_set.jsonl"
MEASUREMENTS = HERE / "measurements"  # your state with your model, so not in the repository
CHECKS = ("search", "both", "answer")
MODEL_CALLS = ("classify", "grade", "wider", "rephrase", "follow_up", "model")
WAYS = ("none", "simple", "multi_step")
ECHO = "What still has to be looked up in the handbook"  # the prompt as a follow-up question
VARIANTS = ("once", "multi_step", "router", "without_index")
GRAPH = ["assistant.py", "crag.py", "graph.py", "multi_step.py", "measure.py"]
CODE = {"once": GRAPH, "multi_step": GRAPH, "router": GRAPH,  # what runs per variant
        "without_index": ["assistant.py", "document.py", "index.py", "without_index.py",
                          "measure.py"]}


def read_jsonl(path=TEST_SET):
    """Test set or run: one line, one dictionary. Empty lines do not count."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def check_case(case, answer):
    """One test case: search, both, answer, plus way, steps, model calls and time."""
    trace, error = Trace(), None
    start = time.perf_counter()
    with redirect_stderr(io.StringIO()) as messages:  # the messages go into the result
        try:
            text, chunks, info = answer(case["question"], trace)
        except Exception as exc:  # an error counts as failed, the run goes on
            text, chunks, info, error = "", [], {}, repr(exc)
    seconds = time.perf_counter() - start
    found = [f"{c.source}#{c.sections[0]}" for c in chunks]
    e = {"question": case["question"], "kind": case["kind"], "known": case.get("known", False),
         "from_trial": case.get("from_trial"), "found": found}
    if case["sources"]:
        e["search"] = bool(set(found) & set(case["sources"]))
        if len(case["sources"]) > 1:  # all sources found, mostly there are two
            e["both"] = set(case["sources"]) <= set(found)
        e["answer"] = all(k.casefold() in text.casefold() for k in case["keywords"])
    else:
        e["answer"] = text in (NOT_THERE, HINT)
    steps = info.get("steps", [])
    follow_ups = [question for question, _ in steps[1:]]
    calls = sum(s["name"] in MODEL_CALLS for s in trace.spans) + info.get("calls", 0)
    e.update(text=text, length=len(text), way=info.get("way", ""), steps=len(steps),
             partial_answers=info.get("partial_answers", 0), follow_ups=follow_ups,
             echo=sum(f.startswith(ECHO) for f in follow_ups), calls=calls,
             read=info.get("read"), seconds=round(seconds, 2),
             invalid=sum(bool(s["data"].get("invalid")) for s in trace.spans),
             error=error, messages=messages.getvalue().splitlines())
    return e


def majority(values):
    return 2 * sum(values) > len(values)


def verdict(old, new):
    """The rule per question: better or worse only if the majority flips."""
    before, after = majority(old), majority(new)
    if before and not after:
        return "worse"
    if after and not before:
        return "better"
    return "wobbles" if len(set(old) | set(new)) > 1 else "same"


def bootstrap(old, new, draws=10_000):
    """As in 4.5, on 0 and 1: the range of the difference in 95 of 100 draws."""
    diff = np.asarray(new, dtype=float) - np.asarray(old, dtype=float)
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(diff), size=(draws, len(diff)))  # with replacement
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def bootstrap_verdict(low, high):
    if low == high == 0:
        return "no difference"
    return "holds" if low > 0 or high < 0 else "may be chance"


def values(runs, key):
    """Per question the values of all runs, only where they exist."""
    per_question = {}
    for run in runs:
        for e in run:
            if key in e:
                per_question.setdefault(e["question"], []).append(e[key])
    return per_question


def groups(run):
    """The rows of the table: per kind, the new kinds split into trial and new,
    plus the known misses from 7.4."""
    g = {}
    for e in run:
        g.setdefault(e["kind"], []).append(e["question"])
    for e in run:
        if e["from_trial"] is not None:
            name = f"{e['kind']} ({'trial' if e['from_trial'] else 'new'})"
            g.setdefault(name, []).append(e["question"])
    g["known misses"] = [e["question"] for e in run if e["known"]]
    return g


def subsets(run):
    """For the criteria: all, the earlier ones from 7.4, the chains, the new chains."""
    return {"all": [e["question"] for e in run],
            "earlier (from 7.4)": [e["question"] for e in run if e["from_trial"] is None],
            "chain": [e["question"] for e in run if e["kind"] == "chain"],
            "chain (new)": [e["question"] for e in run
                            if e["kind"] == "chain" and e["from_trial"] is False]}


def verdicts(old, new, check, questions):
    """The rule per question and the bootstrap, only over these questions."""
    before, after = values(old, check), values(new, check)
    questions = [q for q in questions if q in before and q in after]
    if not questions:
        return f"{check}: –"
    per_question = {q: verdict(before[q], after[q]) for q in questions}
    counts = {v: list(per_question.values()).count(v)
              for v in ("better", "worse", "wobbles", "same")}
    lines = [f"{check}: " + "  ".join(f"{v} {n}" for v, n in counts.items())]
    lines += [f"  {v}: {q}" for q, v in per_question.items() if v != "same"]
    a = np.array([majority(before[q]) for q in questions], dtype=float)
    b = np.array([majority(after[q]) for q in questions], dtype=float)
    low, high = bootstrap(a, b)
    lines.append(f"  by majority {a.mean():.2f} -> {b.mean():.2f}: 95 % between "
                 f"{low:+.2f} and {high:+.2f}, {bootstrap_verdict(low, high)}\n")
    return "\n".join(lines)


def passed(runs, check, questions):
    """How many questions pass by majority, as "3/5"; without the check "–"."""
    per_question = values(runs, check)
    results = [majority(per_question[q]) for q in questions if q in per_question]
    return f"{sum(results)}/{len(results)}" if results else "–"


def mean(runs, key, questions):
    numbers = [e[key] for run in runs for e in run if e["question"] in questions]
    return f"{np.mean(numbers):.1f}" if numbers else "–"


def table(a_runs, b_runs):
    columns = ("Search", "Both", "Answer", "Seconds", "Calls")
    lines = [f"{'Group':<24}{'Count':>6}  " + "  ".join(f"{c:<13}" for c in columns)]
    for name, questions in groups(b_runs[0]).items():
        pairs = [f"{passed(a_runs, c, questions)} → {passed(b_runs, c, questions)}"
                 for c in CHECKS]
        pairs += [f"{mean(a_runs, k, questions)} → {mean(b_runs, k, questions)}"
                  for k in ("seconds", "calls")]
        cells = "  ".join(f"{p:<13}" for p in pairs)
        lines.append(f"{name:<24}{len(questions):>6}  {cells}")
    return "\n".join(lines)


def costs(runs):
    """What the variant costs and what the keyword check does not see."""
    every = [e for run in runs for e in run]
    lines = []
    for name in ("seconds", "calls", "steps", "partial_answers", "length"):
        numbers = [e[name] for e in every]
        lines.append(f"{name:<16} mean {np.mean(numbers):6.1f}, at most {max(numbers)}")
    echo = sum(e["echo"] for e in every)
    lines.append(f"{'echo':<16} {echo} follow-up questions were the prompt")
    invalid = sum(e["invalid"] for e in every)
    errors = sum(e["error"] is not None for e in every)
    lines.append(f"{'invalid':<16} {invalid} model answers without valid JSON")
    lines.append(f"{'errors':<16} {errors} questions with an error (count as failed)")
    read = [e["read"] for e in every if e["read"] is not None]
    if read:
        lines.append(f"{'read':<16} mean {np.mean(read):6.1f}, at most "
                     f"{max(read)}, nothing read {read.count(0)} times")
    return "\n".join(lines)


def at_none(runs):
    """Questions about the handbook that the router sends to none: by majority and in
    any run."""
    kinds = {e["question"]: e["kind"] for e in runs[0]}
    per_question = values(runs, "way")
    handbook = [q for q in per_question if kinds[q] != "off topic"]
    by_majority = [q for q in handbook if majority([w == "none" for w in per_question[q]])]
    return by_majority, [q for q in handbook if "none" in per_question[q]]


def router_table(runs):
    """Kind × way: where the router sends the questions, per question the most common way."""
    per_question = values(runs, "way")
    counter = collections.defaultdict(collections.Counter)
    for e in runs[0]:
        most_common = collections.Counter(per_question[e["question"]]).most_common(1)[0][0]
        counter[e["kind"]][most_common] += 1
    lines = [f"{'Kind':<16}" + "".join(f"{w:>12}" for w in WAYS)]
    for kind, c in counter.items():
        lines.append(f"{kind:<16}" + "".join(f"{c[w]:>12}" for w in WAYS))
    return "\n".join(lines)


def answer_for(variant):
    """answer(question, trace) -> (text, chunks, info) for every variant."""
    if variant == "without_index":
        from without_index import WithoutIndex, answer

        assistant = WithoutIndex()  # loads no index
        return lambda question, trace: answer(assistant, question, trace)
    from assistant import Assistant
    from multi_step import answer, build_graph

    graph = build_graph(Assistant(), router=variant == "router")
    way = {"once": "simple", "multi_step": "multi_step", "router": ""}[variant]
    return lambda question, trace: answer(graph, question, trace, way)


def checksum(path=TEST_SET):
    return hashlib.md5(path.read_bytes()).hexdigest()


def fingerprint(variant):
    """Checksum over the code of the variant: runs with other code do not mix."""
    md5 = hashlib.md5()
    for name in CODE[variant]:
        md5.update((HERE / name).read_bytes())
    return md5.hexdigest()


def run(variant, count):
    answer = answer_for(variant)
    cases, total, code = read_jsonl(), checksum(), fingerprint(variant)
    MEASUREMENTS.mkdir(exist_ok=True)
    for _ in range(count):
        n = 1
        while (MEASUREMENTS / f"{variant}-{n}.jsonl").exists():  # the next free number
            n += 1
        results = []
        for i, case in enumerate(cases, 1):
            print(f"\r{variant}-{n}: {i} of {len(cases)} questions", end="", flush=True)
            e = check_case(case, answer)
            results.append({**e, "variant": variant, "test_set": total, "code": code,
                            "model": os.environ.get("LLM_MODEL")})
        text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in results)
        (MEASUREMENTS / f"{variant}-{n}.jsonl").write_text(text, encoding="utf-8")
        print()


def read_runs(variant):
    paths = sorted(MEASUREMENTS.glob(f"{variant}-*.jsonl"))
    if not paths:
        sys.exit(f"No runs for {variant} in {MEASUREMENTS.name}/")
    return [read_jsonl(p) for p in paths]


def compare(a, b):
    old, new = read_runs(a), read_runs(b)
    if len({e["test_set"] for run in old + new for e in run}) > 1:
        sys.exit("Different test sets: these runs cannot be compared")
    if len({e.get("model") for run in old + new for e in run}) > 1:
        sys.exit("Different models: these runs cannot be compared")
    for name, runs in ((a, old), (b, new)):
        if len({e.get("code") for run in runs for e in run}) > 1:
            sys.exit(f"Different code states in the runs of {name}: "
                     "move old runs into a subfolder")
    print(f"{a}: {len(old)} runs, {b}: {len(new)} runs\n")
    print(table(old, new), "\n")
    for name, runs in ((a, old), (b, new)):
        print(f"Costs {name}:\n{costs(runs)}\n")
    if b == "router":
        print(f"Router, kind × way:\n{router_table(new)}\n")
        by_majority, any_run = at_none(new)
        print(f"Questions about the handbook at “none”: {len(by_majority)} by majority, "
              f"{len(any_run)} in any run")
        for q in any_run:
            print(f"  {'majority' if q in by_majority else 'minority'}: {q}")
        print()
    for name, questions in subsets(new[0]).items():
        print(f"== {name} ({len(questions)} questions)")
        for check in CHECKS:
            print(verdicts(old, new, check, questions))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("variant", choices=VARIANTS)
    p.add_argument("--runs", type=int, default=1)
    p = commands.add_parser("compare")
    p.add_argument("variants", nargs=2, choices=VARIANTS)
    args = parser.parse_args()
    if args.command == "run":
        run(args.variant, args.runs)
    else:
        compare(*args.variants)


if __name__ == "__main__":
    main()
