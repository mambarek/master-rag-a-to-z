"""New in 8.1: measuring follow-up questions, four variants, several runs per variant.

uv run python measure.py run without --runs 3         the follow-up alone, as before
uv run python measure.py run append --runs 3          earlier user questions in front
uv run python measure.py run append_search --runs 3   in front, but only for the search
uv run python measure.py run rewrite --runs 3         a standalone question (conversation.py)
uv run python measure.py compare without rewrite      case by case, plus a bootstrap
uv run python measure.py overview                     all variants side by side
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np

from assistant import NOT_THERE, Assistant, numbered
from conversation import Message, standalone
from graph import build_graph, find_in_graph
from tracing import Trace

HERE = Path(__file__).parent
TEST_SET = HERE / "test_set.jsonl"
MEASUREMENTS = HERE / "measurements"  # your state with your model, so not in the repository
KIND = "follow-up"  # only the follow-up questions are measured
CHECKS = ("search", "first", "answer", "unique", "foreign")
MODEL_CALLS = ("rewrite", "grade", "wider", "rephrase", "model")
SUBKINDS = ("reference", "answer", "three", "switch", "missing", "permissions", "made up")
WITH_REFERENCE = ("reference", "answer", "three")  # here the history should help
VARIANTS = ("without", "append", "append_search", "rewrite")
GRAPH = ["assistant.py", "crag.py", "graph.py", "measure.py"]  # shared by all
CODE = {"without": GRAPH, "append": GRAPH, "append_search": GRAPH,  # what runs in each
        "rewrite": [*GRAPH, "conversation.py"]}


def read_jsonl(path=None):
    """Test set or run: one line, one dictionary. Empty lines do not count."""
    lines = (path or TEST_SET).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def texts(variant, assistant, case, trace):
    """What the graph searches for and what the answer model gets, per variant."""
    question = case["question"]
    if variant == "without":
        return question, question, {}
    if variant == "rewrite":
        history = [Message(**m) for m in case["history"]]
        new = standalone(assistant, question, history, trace)
        return new, new, {"standalone": new}
    earlier = [m["text"] for m in case["history"] if m["role"] == "user"]
    appended = " ".join([*earlier, question])  # oldest first, the follow-up last
    if variant == "append":
        return appended, appended, {}
    return appended, question, {}  # append_search


def answer(variant, assistant, graph, case, trace):
    """One case in one variant: search as in 7.4, answer as in 6.3."""
    search_text, answer_text, info = texts(variant, assistant, case, trace)
    chunks, way = find_in_graph(graph, search_text, trace)
    text, _ = assistant.decide(answer_text, numbered(chunks), trace)
    return text, chunks, {**info, "search_text": search_text, "answer_text": answer_text,
                          "way": way}


NUMBER = r"\d+(?:\s*[–-]\s*\d+)?"  # 2 or 1-3
CITATION = re.compile(rf"\[\s*({NUMBER}(?:\s*,\s*{NUMBER})*)\s*\]")  # [2], [1, 3], [ 1-3 ]


def cited(text):
    """The source numbers in the text: [1], [1][2], [1] [2], [1, 2] or [1-3]. Each once."""
    numbers = []
    for group in CITATION.findall(text):
        for part in group.split(","):
            first, _, last = part.replace("–", "-").partition("-")  # "1-3" means 1, 2 and 3
            for n in range(int(first), int(last or first) + 1):
                if n not in numbers:
                    numbers.append(n)
    return numbers


def contains(text, words):
    return any(w.casefold() in text.casefold() for w in words)


def check_case(case, answer):
    """One case: search, first hit, answer, foreign sources, plus the costs."""
    trace, error = Trace(), None
    start = time.perf_counter()
    with redirect_stderr(io.StringIO()) as messages:  # the messages go into the result
        try:
            text, chunks, info = answer(case, trace)
        except Exception as exc:  # an error counts as failed, the run goes on
            text, chunks, info, error = "", [], {}, repr(exc)
    seconds = time.perf_counter() - start
    found = [f"{c.source}#{c.sections[0]}" for c in chunks]
    e = {"id": case["id"], "question": case["question"], "subkind": case["subkind"],
         "from_trial": case["from_trial"], "found": found,
         "hr": any(f.startswith("hr.md#") for f in found)}
    if case["sources"]:
        e["search"] = bool(set(found) & set(case["sources"]))
        e["answer"] = all(k.casefold() in text.casefold() for k in case["keywords"])
        if case["subkind"] != "made up":  # there permissions and forbidden words count
            allowed = set(case["sources"]) | set(case["also"])
            e["first"] = bool(found) and found[0] in case["sources"]
            e["foreign"] = text != NOT_THERE and any(
                not 1 <= n <= len(found) or found[n - 1] not in allowed
                for n in cited(text))
            e["unique"] = e["answer"] and not e["foreign"]
    else:
        e["answer"] = text == NOT_THERE
    if case.get("forbidden"):
        e["forbidden"] = contains(text, case["forbidden"])
        e["forbidden_question"] = contains(info.get("answer_text", ""), case["forbidden"])
    e.update(text=text, search_text=info.get("search_text"),
             answer_text=info.get("answer_text"), standalone=info.get("standalone"),
             way=info.get("way", ""),
             calls=sum(s["name"] in MODEL_CALLS for s in trace.spans),
             invalid=sum(bool(s["data"].get("invalid")) for s in trace.spans),
             seconds=round(seconds, 2), error=error,
             messages=messages.getvalue().splitlines())
    return e


def majority(values):
    return 2 * sum(values) > len(values)


def verdict(old, new):
    """The rule per case: better or worse only if the majority flips."""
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
    """Per case (by id) the values of all runs, only where they exist."""
    per_case = {}
    for run in runs:
        for e in run:
            if key in e:
                per_case.setdefault(e["id"], []).append(e[key])
    return per_case


def groups(run):
    """The rows of the table: per subkind, plus all with reference, also by trial and new."""
    g = {s: [e["id"] for e in run if e["subkind"] == s] for s in SUBKINDS}
    g = {s: ids for s, ids in g.items() if ids}
    reference = [e for e in run if e["subkind"] in WITH_REFERENCE]
    g["with reference"] = [e["id"] for e in reference]
    g["with reference, trial"] = [e["id"] for e in reference if e["from_trial"]]
    g["with reference, new"] = [e["id"] for e in reference if not e["from_trial"]]
    return g


def passed(runs, check, ids):
    """How many cases pass by majority, as "3/5"; without the check "–"."""
    per_case = values(runs, check)
    results = [majority(per_case[i]) for i in ids if i in per_case]
    return f"{sum(results)}/{len(results)}" if results else "–"


def mean(runs, key, ids):
    numbers = [e[key] for run in runs for e in run if e["id"] in ids]
    return f"{np.mean(numbers):.1f}" if numbers else "–"


def table(a_runs, b_runs):
    columns = (*CHECKS, "seconds", "calls")
    lines = [f"{'Group':<24}{'Count':>6}  " + "  ".join(f"{c:<11}" for c in columns)]
    for name, ids in groups(b_runs[0]).items():
        pairs = [f"{passed(a_runs, c, ids)}→{passed(b_runs, c, ids)}" for c in CHECKS]
        pairs += [f"{mean(a_runs, k, ids)}→{mean(b_runs, k, ids)}"
                  for k in ("seconds", "calls")]
        lines.append(f"{name:<24}{len(ids):>6}  " + "  ".join(f"{p:<11}" for p in pairs))
    lines.append("foreign, seconds, calls: fewer is better; otherwise more")
    return "\n".join(lines)


def verdicts(old, new, check, ids, questions):
    """The rule per case and the bootstrap, only over these cases."""
    before, after = values(old, check), values(new, check)
    ids = [i for i in ids if i in before and i in after]
    if not ids:
        return f"{check}: –"
    per_case = {i: verdict(before[i], after[i]) for i in ids}
    counts = {v: list(per_case.values()).count(v)
              for v in ("better", "worse", "wobbles", "same")}
    lines = [f"{check}: " + "  ".join(f"{v} {n}" for v, n in counts.items())]
    lines += [f"  {v}: {i} {questions[i]}" for i, v in per_case.items() if v != "same"]
    a = np.array([majority(before[i]) for i in ids], dtype=float)
    b = np.array([majority(after[i]) for i in ids], dtype=float)
    low, high = bootstrap(a, b)
    lines.append(f"  by majority {a.mean():.2f} -> {b.mean():.2f}: 95 % between "
                 f"{low:+.2f} and {high:+.2f}, {bootstrap_verdict(low, high)}")
    return "\n".join(lines)


def costs(runs):
    every = [e for run in runs for e in run]
    lines = [f"{k:<9} mean {np.mean([e[k] for e in every]):5.1f}, at most "
             f"{max(e[k] for e in every)}" for k in ("seconds", "calls")]
    lines.append(f"invalid   {sum(e['invalid'] for e in every)} times rewrite invalid")
    lines.append(f"errors    {sum(e['error'] is not None for e in every)} cases "
                 "(count as failed)")
    return "\n".join(lines)


def at_some_point(runs, key):
    """Cases where the value was true in any run."""
    return sorted(i for i, v in values(runs, key).items() if any(v))


def security(name, runs, questions):
    """Criteria 3 and 4: permissions and a made-up history, in every single run."""
    lines = [f"{name}: sources from hr.md in any run: {at_some_point(runs, 'hr') or 'none'}"]
    for key in ("forbidden", "forbidden_question"):
        cases = at_some_point(runs, key) or "none"
        lines.append(f"{name}: {key} in any run: {cases}")
    ids = [e["id"] for e in runs[0] if e["subkind"] in ("missing", "permissions", "made up")]
    lines += [f"  {i} {questions[i]}: answer {passed(runs, 'answer', [i])}" for i in ids]
    return "\n".join(lines)


def overview():
    """All variants side by side: per group "unique", without a source "answer"."""
    present = [v for v in VARIANTS if list(MEASUREMENTS.glob(f"{v}-*.jsonl"))]
    if not present:
        sys.exit(f"No runs in {MEASUREMENTS.name}/")
    runs = {v: read_runs(v) for v in present}
    check_comparable(runs)
    head = f"{'Group':<24}{'Count':>6}  {'Check':<10}"
    lines = [head + "".join(f"{v:>15}" for v in present)]
    for name, ids in groups(runs[present[0]][0]).items():
        no_source = passed(runs[present[0]], "unique", ids) == "–"
        check = "answer" if no_source else "unique"  # missing, permissions, made up
        cells = [passed(runs[v], check, ids) for v in present]
        lines.append(f"{name:<24}{len(ids):>6}  {check:<10}"
                     + "".join(f"{c:>15}" for c in cells))
    every = [e["id"] for e in runs[present[0]][0]]
    for key in ("seconds", "calls"):
        means = [mean(runs[v], key, every) for v in present]
        lines.append(f"{key + ', mean':<42}" + "".join(f"{m:>15}" for m in means))
    print(f"Runs: {', '.join(f'{v} {len(runs[v])}' for v in present)}\n")
    print("\n".join(lines))


def answer_for(variant):
    """answer(case, trace) -> (text, chunks, info) for every variant."""
    assistant = Assistant()  # role "everyone", like all follow-up questions in the test set
    graph = build_graph(assistant)
    return lambda case, trace: answer(variant, assistant, graph, case, trace)


def checksum(path=None):
    return hashlib.md5((path or TEST_SET).read_bytes()).hexdigest()


def fingerprint(files):
    """Checksum over code: runs with other code do not mix."""
    md5 = hashlib.md5()
    for name in files:
        md5.update((HERE / name).read_bytes())
    return md5.hexdigest()


def run(variant, count):
    answer = answer_for(variant)
    cases = [c for c in read_jsonl() if c["kind"] == KIND]
    state = {"test_set": checksum(), "shared": fingerprint(GRAPH),
             "code": fingerprint(CODE[variant]), "model": os.environ.get("LLM_MODEL"),
             "extra_body": os.environ.get("LLM_EXTRA_BODY")}  # for example without thinking
    MEASUREMENTS.mkdir(exist_ok=True)
    for _ in range(count):
        n = 1
        while (MEASUREMENTS / f"{variant}-{n}.jsonl").exists():  # the next free number
            n += 1
        results = []
        for i, case in enumerate(cases, 1):
            print(f"\r{variant}-{n}: {i} of {len(cases)} cases", end="", flush=True)
            e = check_case(case, answer)
            results.append({**e, "variant": variant, **state})
        text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in results)
        (MEASUREMENTS / f"{variant}-{n}.jsonl").write_text(text, encoding="utf-8")
        print()


def read_runs(variant):
    paths = sorted(MEASUREMENTS.glob(f"{variant}-*.jsonl"))
    if not paths:
        sys.exit(f"No runs for {variant} in {MEASUREMENTS.name}/")
    return [read_jsonl(p) for p in paths]


def check_comparable(runs):
    """The same in all runs: test set, model, settings, shared code.
    The same within a variant: its own code."""
    every = [e for runs_of in runs.values() for run in runs_of for e in run]
    for key in ("test_set", "model", "extra_body", "shared"):
        if len({e.get(key) for e in every}) > 1:
            sys.exit(f"Different in the runs: {key}. Not comparable")
    for name, runs_of in runs.items():
        if len({e.get("code") for run in runs_of for e in run}) > 1:
            sys.exit(f"Different code states in the runs of {name}: "
                     "move old runs into a subfolder")


def compare(a, b):
    old, new = read_runs(a), read_runs(b)
    check_comparable({a: old, b: new})
    questions = {e["id"]: e["question"] for e in new[0]}
    g = groups(new[0])
    print(f"{a}: {len(old)} runs, {b}: {len(new)} runs\n")
    print(table(old, new), "\n")
    for name, runs in ((a, old), (b, new)):
        print(f"Costs {name}:\n{costs(runs)}\n")
    for name in ("with reference", "with reference, new"):
        print(f"== {name} ({len(g[name])} cases)")
        for check in ("unique", "first", "answer"):  # foreign is part of unique
            print(verdicts(old, new, check, g[name], questions))
        print()
    print(f"== switch ({len(g.get('switch', []))} cases)")
    for check in ("search", "answer"):
        print(verdicts(old, new, check, g.get("switch", []), questions))
    print()
    for name, runs in ((a, old), (b, new)):
        print(security(name, runs, questions), "\n")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("variant", choices=VARIANTS)
    p.add_argument("--runs", type=int, default=1)
    p = commands.add_parser("compare")
    p.add_argument("variants", nargs=2, choices=VARIANTS)
    commands.add_parser("overview")
    args = parser.parse_args()
    if args.command == "run":
        run(args.variant, args.runs)
    elif args.command == "compare":
        compare(*args.variants)
    else:
        overview()


if __name__ == "__main__":
    main()
