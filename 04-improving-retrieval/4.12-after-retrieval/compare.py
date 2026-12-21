"""Lesson 4.12: what the answers show.

Reads only answers.jsonl and judgements.jsonl, without a model and without Qdrant, and
compares as in 4.9: per question 1 or 0, the difference, a range from 10,000 draws, the
p-value and strictly over all eight key comparisons. Only questions that both sides have
are compared.

Usage:
  uv run python compare.py baselines     # no sources, evidence chunk alone
  uv run python compare.py observation   # delivery as in 4.10, by place of the evidence
  uv run python compare.py further       # evidence further back: the same in the trial
  uv run python compare.py place         # evidence chunk at the front, middle, back
  uv run python compare.py distractors   # similar and dissimilar distractors
  uv run python compare.py order         # real search: best first, best last, edges
  uv run python compare.py budget|sentences|selection
  uv run python compare.py judgements [part]   # without a part: the eight key comparisons
  uv run python compare.py costs         # tokens and seconds, the fitted line
  uv run python compare.py cases [line] [word]   # one question, small front and middle
Measure your own files: write ANSWERS=<file> JUDGEMENTS=<file> in front of the command;
costs needs no judgements.
"""
import dataclasses
import functools
import statistics
import sys
import textwrap
from dataclasses import dataclass

import numpy as np

import after_retrieval as A  # lies next to it; appends the folders from 4.10 and 4.9
import judge as J
from measure import difference_text, step_by_step  # from 4.9

# compare() from 4.10 under a name of its own: range, word, p-value, better and worse.
C10 = A.load(A.HERE.parent / "4.10-more-context" / "compare.py", "compare_4_10")
# Line for the cases: here the middle costs the answer. At the example line 37 of 4.10 to
# 4.12 the front answer already cites a neighbouring chunk.
CASE_LINE = 45  # When do I have to tell my employer that I'm pregnant?
number = A.number


class Data:
    """Answers and judgements; without arguments the files (ANSWERS, JUDGEMENTS or the
    included ones)."""

    def __init__(self, answers=None, judgements=None):
        if answers is None:
            answers = A.read_answers(A.file(), A.test_set())
        self.answers = answers
        if judgements is not None:
            self.judgements = judgements  # otherwise on first use, see below

    @functools.cached_property
    def judgements(self) -> dict:
        """The judgements only on first use, then remembered: costs needs no judge and
        also runs with your own answers that have no judgements yet."""
        return J.read_judgements(J.file(), self.answers)

    def lines(self, condition: str) -> list[int]:
        """The lines in the test set that have an answer (without placeholders)."""
        return sorted(no for (c, no), e in self.answers.items()
                      if c == condition and "missing" not in e)

    def values(self, condition: str, metric: str) -> dict[int, float]:
        """Per question 1 or 0. correct: grade of the judge ("unreadable" is not correct);
        cited: the answer names the evidence chunk; evidence: the evidence chunk was in the
        context."""
        values = {}
        for no in self.lines(condition):
            e = self.answers[condition, no]
            if metric == "correct":
                yes = self.judgements[condition, no]["grade"] == "correct"
            elif metric == "cited":
                yes = A.cited(e["answer"], e["gold_no"])
            else:
                yes = e["evidence_in_context"]
            values[no] = float(yes)
        return values

    def unreadable(self, conditions) -> int:
        return sum(self.judgements[c, no]["grade"] == "unreadable"
                   for c in conditions for no in self.lines(c))


# ---------- Comparing as in 4.9 and 4.10 ----------
@dataclass
class PerQuestion:
    """How compare() from 4.10 sees the values: under "budget 0" per question 1 or 0."""
    name: str
    budget: dict


def comparison(d: Data, old: str, new: str, metric: str = "correct"):
    """new against old, question by question, only over the questions both have."""
    wo, wn = d.values(old, metric), d.values(new, metric)
    common = sorted(set(wo) & set(wn))
    if not common:
        raise SystemExit(f"{new} and {old} have no question in common.")
    c = C10.compare(PerQuestion(old, {0: [wo[no] for no in common]}),
                    PerQuestion(new, {0: [wn[no] for no in common]}), "B0")
    return dataclasses.replace(c, metric=metric)


# (label, old, new, metric). The eight key comparisons, fixed after the trials and before
# this code ran.
KEY = [
    ("K1", "small front", "small middle", "correct"),
    ("K2", "small front", "small middle", "cited"),
    ("K3", "small front", "small dissimilar", "correct"),
    ("K4", "large front", "large middle", "correct"),
    ("K5", "best first", "edges", "correct"),
    ("K6", "best first", "budget 600", "correct"),
    ("K7", "best first", "sentences ≥ 0.50", "correct"),
    ("K8", "best first", "selection", "correct"),
]
_K = {k: (k, old, new, metric) for k, old, new, metric in KEY}
TABLES = {
    "baselines": ["no sources", "evidence alone", "evidence alone small"],
    "place": ["large front", "large middle", "large back", "small front", "small middle",
              "small back"],
    "distractors": ["evidence alone small", "small front", "small middle",
                    "small dissimilar"],
    "order": ["best first", "best last", "edges", "merged"],
    "budget": ["best first", "budget 1,100", "budget 600"],
    "sentences": ["best first", "sentences ≥ 0.50", "sentences ≥ 0.55"],
    "selection": ["best first", "selection"],
}
# Judgements per part. Without a K number: shown, but no key message.
JUDGEMENTS = {
    "place": [_K["K1"], _K["K2"], ("", "small front", "small back", "correct"), _K["K4"]],
    "distractors": [("", "evidence alone small", "small front", "correct"),
                    ("", "evidence alone small", "small middle", "correct"), _K["K3"],
                    ("", "evidence alone small", "small dissimilar", "correct")],
    "order": [_K["K5"], ("", "best first", "best last", "correct"),
              ("", "best first", "merged", "correct")],
    "budget": [_K["K6"], ("", "best first", "budget 1,100", "correct")],
    "sentences": [_K["K7"], ("", "best first", "sentences ≥ 0.55", "correct")],
    "selection": [_K["K8"]],
}


def verdict_line(d: Data, label: str, old: str, new: str, metric: str) -> str:
    """"K1 small middle vs small front: correct -0.17, holds (+2/−13)": in brackets, on how
    many questions new is better and on how many worse."""
    c = comparison(d, old, new, metric)
    return (f"{label} {new} vs {old}: {metric} {difference_text(c.difference)}, "
            f"{c.word} (+{c.better}/−{c.worse})").lstrip()


KEY_HEAD = f"{'Comparison (new vs old)':<40}{'Metric':>8}{'Diff':>7}{'p':>8}{'single':>9}" \
           f"{'strict':>7}"


def key_lines(d: Data) -> list[str]:
    """The eight key comparisons. single: range without zero; strict: step by step over
    all eight (4.9)."""
    cs = [comparison(d, old, new, metric) for _, old, new, metric in KEY]
    strict = step_by_step([c.p for c in cs])
    lines = [KEY_HEAD]
    for (k, old, new, metric), c, s in zip(KEY, cs, strict):
        p = "<0.001" if c.p < 0.001 else f"{c.p:.3f}"
        yes = ["yes" if x else "no" for x in (c.word.startswith("holds"), s)]
        lines.append(f"{k + ' ' + new + ' vs ' + old:<40}{metric:>8}"
                     f"{difference_text(c.difference):>7}{p:>8}{yes[0]:>9}{yes[1]:>7}")
    return lines


# ---------- Tables ----------
HEAD = (f"{'Condition':<20}{'n':>4}{'correct':>9}{'cited':>7}{'evidence':>10}"
        f"{'tokens avg':>11}{'s avg':>6}")


def row(d: Data, condition: str) -> str:
    """One row of the table: n, correct, cited, evidence in context, prompt tokens and
    seconds of the answer on average; for selection plus the seconds of the selection."""
    n = len(d.lines(condition))
    count = {m: int(sum(d.values(condition, m).values())) for m in ("correct", "cited",
                                                                   "evidence")}
    without = condition == "no sources"
    es = [d.answers[condition, no] for no in d.lines(condition)]
    text = (f"{condition:<20}{n:>4}{count['correct']:>9}"
            f"{'–' if without else count['cited']:>7}"
            f"{'–' if without else count['evidence']:>10}"
            f"{number(np.mean([e['prompt_tokens'] for e in es])):>11}"
            f"{np.mean([e['seconds'] for e in es]):>6.1f}")
    if condition == "selection":
        text += f"  + select {np.mean([e['selection']['seconds'] for e in es]):.1f} s"
    return text


def table(d: Data, names: list[str]) -> list[str]:
    lines = [HEAD] + [row(d, c) for c in names]
    if count := d.unreadable(names):
        lines.append(f"unreadable: {count} judgements, they count as not correct")
    return lines


# ---------- More commands ----------
PLACES = ("evidence chunk in place 1", "further back", "not in the context")


def place(gold_no) -> str:
    return PLACES[2] if gold_no is None else PLACES[0] if gold_no == 1 else PLACES[1]


def command_observation(d: Data) -> list[str]:
    """Delivered as in 4.10 (neighbours merged): correct by place of the evidence."""
    correct = d.values("merged", "correct")
    lines = [f"{'Delivery as in 4.10, evidence chunk':<36}{'correct':>14}"]
    for name in PLACES:
        nos = [no for no in correct if place(d.answers["merged", no]["gold_no"]) == name]
        lines.append(f"{name:<36}{int(sum(correct[no] for no in nos)):>7} of {len(nos)}")
    return lines


def command_further(d: Data) -> list[str]:
    """The questions of the observation whose evidence chunk lay further back, in the
    experiment: is it the place or the questions?"""
    nos = [no for no in d.lines("merged")
           if place(d.answers["merged", no]["gold_no"]) == PLACES[1]]
    lines = [textwrap.shorten(f"Evidence further back for line {', '.join(map(str, nos))}",
                              86, placeholder=" …"), f"{'Condition':<20}{'correct':>14}"]
    for c in ("merged", "evidence alone", "large front", "large middle", "large back"):
        v = d.values(c, "correct")
        lines.append(f"{c:<20}{int(sum(v[no] for no in nos)):>7} of {len(nos)}")
    return lines


def command_costs(d: Data) -> list[str]:
    """Tokens and seconds per condition, plus a line through all answers of the real search
    without selection: seconds = a · prompt tokens + b · answer tokens + c."""
    head = (f"{'Condition':<20}{'prompt avg':>11}{'answer avg':>11}{'s avg':>6}"
            f"{'s median':>9}{'select s':>10}")
    lines = [head]
    for c in ("best first", "budget 1,100", "budget 600", "sentences ≥ 0.50", "selection"):
        es = [d.answers[c, no] for no in d.lines(c)]
        seconds = [e["seconds"] for e in es]
        more = ""
        if c == "selection":
            more = f"{np.mean([e['selection']['seconds'] for e in es]):.1f}"
        lines.append(f"{c:<20}{number(np.mean([e['prompt_tokens'] for e in es])):>11}"
                     f"{np.mean([e['answer_tokens'] for e in es]):>11.0f}"
                     f"{np.mean(seconds):>6.1f}{statistics.median(seconds):>9.1f}"
                     f"{more:>10}")
    es = [d.answers[c, no] for c in A.SEARCH if c != "selection" for no in d.lines(c)]
    prompt = np.array([e["prompt_tokens"] for e in es], dtype=float)
    x = np.column_stack([prompt, [e["answer_tokens"] for e in es], np.ones(len(es))])
    (a, b, c), *_ = np.linalg.lstsq(x, np.array([e["seconds"] for e in es]), rcond=None)
    lines.append(f"A line through {len(es)} answers (prompt {number(prompt.min())} to "
                 f"{number(prompt.max())} tokens):")
    lines.append(f"  {a * 1000:.2f} s per 1,000 tokens read, {b * 1000:.0f} ms per "
                 f"answer token, intercept {c:.2f} s")
    return lines


def command_cases(d: Data, line=CASE_LINE, word: str | None = None) -> list[str]:
    """One question with the evidence chunk at the front and in the middle: answer,
    citation, grade. With word: in which source of the middle it stands."""
    if ("small front", line) not in d.answers:
        raise SystemExit(f"Line {line} does not exist.")
    lines = [textwrap.shorten(f"Line {line}: {d.answers['small front', line]['question']}",
                              86, placeholder=" …")]
    for c in ("small front", "small middle"):
        e = d.answers[c, line]
        if "missing" in e:
            lines.append(f"{c}: no small chunk holds the whole evidence sentence")
            continue
        yes = "yes" if A.cited(e["answer"], e["gold_no"]) else "no"
        lines.append(f"{c:<12} evidence chunk [{e['gold_no']}] of {e['chunks']}, cited: "
                     f"{yes}, grade: {d.judgements[c, line]['grade']}")
        lines += textwrap.wrap(e["answer"], 86, initial_indent="  ",
                               subsequent_indent="  ", max_lines=2, placeholder=" …")
    middle = d.answers["small middle", line]
    if word and "missing" not in middle:
        for k, t in enumerate(middle["sources"], 1):
            text = " ".join(t.split("\n", 1)[-1].split())  # without header line, one line
            if (i := text.find(word)) >= 0:
                # about 30 characters before and 40 after, cut at word boundaries
                front = text[:i] if i <= 30 else "…" + text[i - 30:i].split(" ", 1)[-1]
                back = text[i + len(word):]
                if len(back) > 40:
                    back = back[:40].rsplit(" ", 1)[0] + " …"
                lines.append(textwrap.shorten(f"\"{word}\" stands in [{k}]: {front}{word}"
                                              f"{back}", 86, placeholder=" …"))
                break
        else:
            lines.append(f"\"{word}\" stands in no source.")
    return lines


def output(d: Data, arguments: list[str]) -> list[str]:
    """The lines of a command; wrong arguments: SystemExit with the usage."""
    command, rest = (arguments[0], arguments[1:]) if arguments else ("", [])
    if command in TABLES and not rest:
        return table(d, TABLES[command])
    if command == "judgements" and not rest:
        return key_lines(d)
    if command == "judgements" and len(rest) == 1 and rest[0] in JUDGEMENTS:
        return [verdict_line(d, *j) for j in JUDGEMENTS[rest[0]]]
    if command == "costs" and not rest:
        return command_costs(d)
    if command == "observation" and not rest:
        return command_observation(d)
    if command == "further" and not rest:
        return command_further(d)
    if command == "cases" and len(rest) <= 2 and (not rest or rest[0].isdigit()):
        return command_cases(d, int(rest[0]) if rest else CASE_LINE,
                             rest[1] if len(rest) == 2 else None)
    raise SystemExit(__doc__)


def main():
    print("\n".join(output(Data(), sys.argv[1:])))


if __name__ == "__main__":
    main()
