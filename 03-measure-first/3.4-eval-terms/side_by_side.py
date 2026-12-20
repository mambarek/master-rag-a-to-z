"""Lesson 3.4: our judge, ragas and deepeval side by side, on the same 74 answers.

Usage in this folder (course environment, standard library only):
  uv run python side_by_side.py [answer | search | differences | hand-grades]
  uv run python side_by_side.py changed old.jsonl new.jsonl
"""
import json
import statistics
import sys
import textwrap
from pathlib import Path

from cases import HERE, load

RAGAS = HERE / "example" / "ragas.jsonl"
DEEPEVAL = HERE / "example" / "deepeval.jsonl"
HAND_GRADES = HERE.parent / "3.3-answers" / "solution-hand-grades.jsonl"


def read(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {record["number"]: record for record in map(json.loads, lines)}


def hit3(case):
    """As in 3.2: 1 if a correct source is among the first three."""
    if not case["sources"]:
        return None
    return float(any(s in case["sources"] for s in case["found"][:3]))


def mean(values):
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def groups(cases, without_missing=False):
    """The cases per kind, in the order of the test set, and finally all of them."""
    if without_missing:
        cases = [c for c in cases if c["kind"] != "missing"]
    kinds = list(dict.fromkeys(c["kind"] for c in cases))
    return [(kind, [c for c in cases if c["kind"] == kind]) for kind in kinds] + [
        ("total", cases)]


def per_tool(group, ragas, deepeval, keys):
    numbers = [c["number"] for c in group]
    return [mean(run[n][k] for n in numbers)
            for k in keys for run in (ragas, deepeval)]


def answer_rows(cases, ragas, deepeval):
    return [(kind, len(group), mean(c["correct"] for c in group),
             *per_tool(group, ragas, deepeval, ("faithfulness", "answer_relevancy")))
            for kind, group in groups(cases)]


def search_rows(cases, ragas, deepeval):
    return [(kind, len(group), mean(hit3(c) for c in group),
             *per_tool(group, ragas, deepeval, ("context_recall", "context_precision")))
            for kind, group in groups(cases, without_missing=True)]


def differences(a, b, key, limit=0.5):
    """Cases in which two runs differ by `limit` or more; correlation."""
    pairs = [(n, a[n][key], b[n][key]) for n in sorted(a) if n in b]
    pairs = [(n, x, y) for n, x, y in pairs if x is not None and y is not None]
    numbers = [n for n, x, y in pairs if round(abs(x - y), 2) >= limit]
    try:
        r = statistics.correlation([x for _, x, _ in pairs], [y for _, _, y in pairs])
    except statistics.StatisticsError:  # one run gives the same score everywhere
        r = None
    return numbers, r


def changed(old, new, key):
    """Which cases are higher and which lower, compared to two decimal places."""
    higher, lower = [], []
    for n in sorted(old):
        x, y = old[n][key], new.get(n, {}).get(key)
        if x is None or y is None or round(x, 2) == round(y, 2):
            continue
        (higher if y > x else lower).append(n)
    return higher, lower


def hand_grade_rows(cases, ragas, deepeval, hand):
    """Fine means: grade "correct" from 4, for the tools Faithfulness from 0.7."""
    correct = {c["number"]: c["correct"] for c in cases}
    rows, same = [], {"Judge": 0, "ragas": 0, "deepeval": 0}
    for n, grade in sorted(hand.items()):
        r, d = ragas[n]["faithfulness"], deepeval[n]["faithfulness"]
        rows.append((n, grade, correct[n], r, d))
        fine = grade >= 4
        same["Judge"] += (correct[n] >= 4) == fine
        same["ragas"] += r is not None and (r >= 0.7) == fine
        same["deepeval"] += d is not None and (d >= 0.7) == fine
    return rows, same


def number(value, width):
    return f"{'-':>{width}}" if value is None else f"{value:>{width}.2f}"


def print_no_score(numbers, ragas, deepeval, keys):
    missing = [f"{name} case {n} ({k})" for name, run in (("ragas", ragas),
                                                         ("deepeval", deepeval))
               for n in numbers for k in keys if run[n][k] is None]
    print(textwrap.fill("no score: " + (", ".join(missing) or "none"), 80))


def print_answer(cases, ragas, deepeval):
    print(f"The answer: all {len(cases)} questions (judge 1 to 5, tools 0 to 1)\n")
    print(f"{'':<15}{'Judge':>8}{'Faithfulness':>20}{'Answer Relevancy':>20}")
    print(f"{'Kind':<11}{'n':>4}{'correct':>8}" + f"{'ragas':>10}{'deepeval':>10}" * 2)
    for kind, count, *values in answer_rows(cases, ragas, deepeval):
        print(f"{kind:<11}{count:>4}" + number(values[0], 8)
              + "".join(number(v, 10) for v in values[1:]))
    print_no_score([c["number"] for c in cases], ragas, deepeval,
                   ("faithfulness", "answer_relevancy"))


def print_search(cases, ragas, deepeval):
    rows = search_rows(cases, ragas, deepeval)
    print(f'The search: {rows[-1][1]} questions with a source (without "missing")\n')
    print(f"{'':<25}{'Context Recall':>20}{'Context Precision':>20}")
    print(f"{'Kind':<11}{'n':>4}{'Hit@3':>10}" + f"{'ragas':>10}{'deepeval':>10}" * 2)
    for kind, count, *values in rows:
        print(f"{kind:<11}{count:>4}" + "".join(number(v, 10) for v in values))
    numbers = [c["number"] for c in cases if c["kind"] != "missing"]
    print_no_score(numbers, ragas, deepeval, ("context_recall", "context_precision"))


def print_differences(ragas, deepeval):
    for key, name in (("faithfulness", "Faithfulness"),
                      ("answer_relevancy", "Answer Relevancy")):
        numbers, r = differences(ragas, deepeval, key)
        print(f"{name}, ragas vs deepeval: {len(numbers)} cases differ by 0.5 or more")
        print(textwrap.fill("No. " + " ".join(map(str, numbers)), 80))
        print("Correlation: " + ("not computable" if r is None else f"{r:.2f}") + "\n")


def print_hand_grades(cases, ragas, deepeval, hand):
    rows, same = hand_grade_rows(cases, ragas, deepeval, hand)
    print("Hand grades from 3.3: fine means correct from 4, for the tools from 0.7\n")
    print(f"{'No':>3}{'Hand':>6}{'Judge':>7}{'ragas':>8}{'deepeval':>10}")
    for n, grade, judge, r, d in rows:
        print(f"{n:>3}{grade:>6}{judge:>7}" + number(r, 8) + number(d, 10))
    print("\nsame verdict as the hand: "
          + ", ".join(f"{name} {value} of {len(rows)}" for name, value in same.items()))


def print_changed(old, new, key="faithfulness"):
    higher, lower = changed(old, new, key)
    before = mean(old[n][key] for n in old)
    after = mean(new[n][key] for n in new)
    print(f"{key}: mean {number(before, 4)} -> {number(after, 4)}")
    print(f"higher: {len(higher)} (no. {' '.join(map(str, higher))})")
    print(f"lower: {len(lower)} (no. {' '.join(map(str, lower))})")
    print(f"same: {len(old) - len(higher) - len(lower)}")


def main():
    command, *rest = sys.argv[1:] or ["all"]
    if command == "changed" and len(rest) == 2:
        print_changed(read(rest[0]), read(rest[1]))
        return
    cases, ragas, deepeval = load(), read(RAGAS), read(DEEPEVAL)
    hand = {n: record["correct"] for n, record in read(HAND_GRADES).items()}
    parts = {
        "answer": lambda: print_answer(cases, ragas, deepeval),
        "search": lambda: print_search(cases, ragas, deepeval),
        "differences": lambda: print_differences(ragas, deepeval),
        "hand-grades": lambda: print_hand_grades(cases, ragas, deepeval, hand),
    }
    if command == "all":
        for part in parts.values():
            part()
            print()
    elif command in parts:
        parts[command]()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
