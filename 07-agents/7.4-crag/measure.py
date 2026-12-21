"""New in 7.4: measuring without and with CRAG, several runs per variant.

uv run python measure.py run without --runs 3    like the gate from 6.3
uv run python measure.py run hand --runs 3       with crag.py
uv run python measure.py run graph               with graph.py
uv run python measure.py compare without hand    question by question, plus a bootstrap
"""
import argparse
import hashlib
import io
import json
import sys
import time
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from assistant import NOT_THERE, numbered
from tracing import Trace

HERE = Path(__file__).parent
TEST_SET = HERE / "test_set.jsonl"
MEASUREMENTS = HERE / "measurements"  # your state with your model, so not in the repository
CHECKS = ("search", "answer")
STEPS = ("grade", "wider", "rephrase")  # one model call per span
WAYS = ("without", "first", "wider", "new", "fallback")
NEW_KIND = "other words"
CODE = {"without": ["assistant.py"], "hand": ["assistant.py", "crag.py"],  # search and check
        "graph": ["assistant.py", "crag.py", "graph.py"]}


def read_jsonl(path=TEST_SET):
    """Test set or run: one line, one dictionary. Empty lines do not count."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def check_case(assistant, case, find):
    """One test case as in the gate from 6.3, plus way, model calls and time."""
    trace = Trace()
    start = time.perf_counter()
    with redirect_stderr(io.StringIO()) as messages:  # the messages go into the result
        chunks, way = find(case["question"], trace)
        text, _ = assistant.decide(case["question"], numbered(chunks), trace)
    seconds = time.perf_counter() - start
    found = [f"{c.source}#{c.sections[0]}" for c in chunks]
    e = {"question": case["question"], "kind": case["kind"], "known": case.get("known", False),
         "found": found}
    if case["sources"]:
        e["search"] = bool(set(found) & set(case["sources"]))
        e["answer"] = all(k.casefold() in text.casefold() for k in case["keywords"])
    else:
        e["answer"] = text == NOT_THERE
    e.update(text=text, way=way, calls=sum(s["name"] in STEPS for s in trace.spans),
             seconds=round(seconds, 2), messages=messages.getvalue().splitlines())
    return e


def majority(values):
    return 2 * sum(values) > len(values)


def verdict(without, with_):
    """The rule per question: better or worse only if the majority flips."""
    before, after = majority(without), majority(with_)
    if before and not after:
        return "worse"
    if after and not before:
        return "better"
    return "wobbles" if len(set(without) | set(with_)) > 1 else "same"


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


def values(runs, check):
    """Per question the results of all runs for one check, only where it exists."""
    per_question = {}
    for run in runs:
        for e in run:
            if check in e:
                per_question.setdefault(e["question"], []).append(e[check])
    return per_question


def groups(run):
    """The rows of the table: per kind, plus known misses and new questions."""
    g = {}
    for e in run:
        g.setdefault(e["kind"], []).append(e["question"])
    g["known misses"] = [e["question"] for e in run if e["known"]]
    g["new questions"] = [e["question"] for e in run
                          if e["kind"] == NEW_KIND and not e["known"]]
    return g


def passed(runs, check, questions):
    """How many questions pass by majority, as "3/5"; without the check "–"."""
    per_question = values(runs, check)
    results = [majority(per_question[q]) for q in questions if q in per_question]
    return f"{sum(results)}/{len(results)}" if results else "–"


def seconds(runs, questions):
    times = [e["seconds"] for run in runs for e in run if e["question"] in questions]
    return f"{np.mean(times):.1f}" if times else "–"


def table(without_runs, with_runs):
    lines = [f"{'Group':<22}{'Count':>6}  {'Search w/o → with':<18}  "
             f"{'Answer w/o → with':<18}  Seconds w/o → with"]
    for name, questions in groups(with_runs[0]).items():
        columns = [f"{passed(without_runs, c, questions)} → "
                   f"{passed(with_runs, c, questions)}" for c in CHECKS]
        time_ = f"{seconds(without_runs, questions)} → {seconds(with_runs, questions)}"
        lines.append(f"{name:<22}{len(questions):>6}  {columns[0]:<18}  {columns[1]:<18}  "
                     f"{time_}")
    return "\n".join(lines)


def ways(runs):
    """How often each way came up and how often the search passed after it."""
    every = [e for run in runs for e in run]
    lines = []
    for way in WAYS:
        cases = [e for e in every if e["way"] == way]
        if cases:
            search = [e["search"] for e in cases if "search" in e]
            lines.append(f"{way:<10}{len(cases):>4} times, search passed after it "
                         f"{sum(search)} of {len(search)}")
    calls, times = [e["calls"] for e in every], [e["seconds"] for e in every]
    lines.append(f"Model calls for checking per question: mean {np.mean(calls):.1f}, "
                 f"at most {max(calls)}")
    lines.append(f"Seconds per question: mean {np.mean(times):.1f}, "
                 f"at most {max(times):.1f}")
    return "\n".join(lines)


def find_for(variant, assistant):
    """find(question, trace) -> (chunks, way) for every variant."""
    if variant == "without":
        return lambda question, trace: (assistant.find(question, trace), "without")
    if variant == "hand":
        from crag import find_checked

        return lambda question, trace: find_checked(assistant, question, trace)
    from graph import build_graph, find_in_graph

    graph = build_graph(assistant)
    return lambda question, trace: find_in_graph(graph, question, trace)


def checksum(path=TEST_SET):
    return hashlib.md5(path.read_bytes()).hexdigest()


def fingerprint(variant):
    """Checksum over the code of the variant: runs with other code do not mix."""
    md5 = hashlib.md5()
    for name in CODE[variant]:
        md5.update((HERE / name).read_bytes())
    return md5.hexdigest()


def run(variant, count):
    from assistant import Assistant

    assistant = Assistant()
    find = find_for(variant, assistant)
    cases, total, code = read_jsonl(), checksum(), fingerprint(variant)
    MEASUREMENTS.mkdir(exist_ok=True)
    for _ in range(count):
        n = 1
        while (MEASUREMENTS / f"{variant}-{n}.jsonl").exists():  # the next free number
            n += 1
        results = []
        for i, case in enumerate(cases, 1):
            print(f"\r{variant}-{n}: {i} of {len(cases)} questions", end="", flush=True)
            e = check_case(assistant, case, find)
            results.append({**e, "variant": variant, "test_set": total, "code": code})
        text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in results)
        (MEASUREMENTS / f"{variant}-{n}.jsonl").write_text(text, encoding="utf-8")
        print()


def read_runs(variant):
    paths = sorted(MEASUREMENTS.glob(f"{variant}-*.jsonl"))
    if not paths:
        sys.exit(f"No runs for {variant} in {MEASUREMENTS.name}/")
    return [read_jsonl(p) for p in paths]


def compare(a, b):
    without, with_ = read_runs(a), read_runs(b)
    if len({e["test_set"] for run in without + with_ for e in run}) > 1:
        sys.exit("Different test sets: these runs cannot be compared")
    for name, runs in ((a, without), (b, with_)):
        if len({e.get("code") for run in runs for e in run}) > 1:
            sys.exit(f"Different code states in the runs of {name}: "
                     "move old runs into a subfolder")
    print(f"{a}: {len(without)} runs, {b}: {len(with_)} runs\n")
    print(table(without, with_), "\n")
    print(f"Ways with {b}:\n{ways(with_)}\n")
    for check in CHECKS:
        before, after = values(without, check), values(with_, check)
        questions = [q for q in before if q in after]
        verdicts = {q: verdict(before[q], after[q]) for q in questions}
        counts = {v: list(verdicts.values()).count(v)
                  for v in ("better", "worse", "wobbles", "same")}
        print(f"{check}: " + "  ".join(f"{v} {n}" for v, n in counts.items()))
        for q, v in verdicts.items():
            if v in ("worse", "wobbles"):
                print(f"  {v}: {q}")
        old = np.array([majority(before[q]) for q in questions], dtype=float)
        new = np.array([majority(after[q]) for q in questions], dtype=float)
        low, high = bootstrap(old, new)
        print(f"  by majority {old.mean():.2f} -> {new.mean():.2f}: 95 % between "
              f"{low:+.2f} and {high:+.2f}, {bootstrap_verdict(low, high)}\n")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("variant", choices=["without", "hand", "graph"])
    p.add_argument("--runs", type=int, default=1)
    p = commands.add_parser("compare")
    p.add_argument("variants", nargs=2)
    args = parser.parse_args()
    if args.command == "run":
        run(args.variant, args.runs)
    else:
        compare(*args.variants)


if __name__ == "__main__":
    main()
