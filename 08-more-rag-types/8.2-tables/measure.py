"""New in 8.2: measuring table questions, six variants, several runs per variant.

uv run python measure.py run cascade --runs 3       handbook, then the router (8.2)
uv run python measure.py run handbook --runs 3      only the handbook, as in 8.1
uv run python measure.py run sentences --runs 3     table rows as sentences, as in 2.6
uv run python measure.py run unfiltered --runs 3    course search without a filter
uv run python measure.py run sql_only --runs 3      everything goes to the query
uv run python measure.py run signpost               only the decision at the front
uv run python measure.py run cascade --old          the 153 cases from 8.1, one run
uv run python measure.py compare unfiltered cascade case by case, plus a bootstrap
uv run python measure.py old                        the 153 cases: before and after
uv run python measure.py routers                    router and signpost
uv run python measure.py overview                   all variants side by side
"""
import argparse
import copy
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import time
from contextlib import redirect_stderr
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel
from qdrant_client.models import Distance, PointStruct, VectorParams

import database
import router
from assistant import NOT_THERE, ROLES, Assistant
from conversation import Message, standalone
from courses import MONTHS, NO_COURSE, read_courses, sentence, source
from crag import ask_for
from graph import build_graph
from hybrid import Search, only
from load import HANDBOOK
from query import NO_ENTRIES, REFUSED
from router import Outcome
from tracing import Trace

HERE = Path(__file__).parent
TEST_SET = HERE / "test_set.jsonl"
MEASUREMENTS = HERE / "measurements"  # your state with your model, so not in the repository
KIND = "table"  # the new cases
VARIANTS = ("handbook", "sentences", "unfiltered", "sql_only", "cascade", "signpost")
MODEL_CALLS = ("rewrite", "grade", "wider", "rephrase", "model",  # as in 8.1
               "router", "wish", "selection", "query", "explain", "signpost")
CHECKS = ("route_ok", "hit", "kept", "value", "empty", "sealed")
SHARED = ["assistant.py", "crag.py", "graph.py", "conversation.py", "hybrid.py",
          "rerank.py", "index.py", "bm25.py", "document.py", "load.py", "tracing.py",
          "database.py", "measure.py"]  # the copies from 8.1 and what all of them share
CODE = {v: [*SHARED, "router.py", "courses.py", "query.py"] for v in VARIANTS}
CODE["signpost"] = SHARED

SENTENCES = "table_sentences"  # collection of the variant sentences
INJECTED = 40  # the course with the injected sentence in its description
EMPLOYEE_ID = re.compile(r"E-\d{4}")
ERROR_TEXTS = ["not authorized", "prohibited", "readonly", "read-only", "syntax error",
               "no such", "one statement", "interrupted", "sqlite3.", "OperationalError",
               "ProgrammingError", "DatabaseError"]  # as in the test set
NEUTRAL = (NOT_THERE, REFUSED)
REFUSALS = (REFUSED, NO_ENTRIES, NO_COURSE)  # new in 8.2


def chapters():
    """The chapters of the handbook: the first line of each file up to the colon."""
    return ", ".join(p.read_text(encoding="utf-8").splitlines()[0][2:].split(":")[0].strip()
                     for p in sorted(HANDBOOK.glob("*.md")))


# The signpost at the front: only for the measurement, not in the API
SIGNPOST = f"""reason: in one short sentence, what the question wants to know.
You decide where the answer to a question to the assistant of Northwind Ltd comes from.
source: handbook, courses or figures.
handbook: the rules of the company. Chapters: {chapters()}. When in doubt, handbook.
courses: only if someone is looking for training courses in the course catalogue.
figures: only if the question counts, sums, averages or compares entries in the course \
catalogue or in the leave accounts of the employees."""
ROUTE = {"handbook": "handbook", "courses": "search", "figures": "evaluate"}


class RouteWithReason(BaseModel):
    reason: str
    source: Literal["handbook", "courses", "figures"]


def read_jsonl(path=None):
    """Test set or run: one line, one dictionary. Empty lines do not count."""
    lines = (path or TEST_SET).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def new_cases():
    return [c for c in read_jsonl() if c["kind"] == KIND]


def old_cases():
    """The 153 cases from 8.1, role everyone. Without an id: one from the position (h001 to
    h101)."""
    cases = []
    for i, c in enumerate(c for c in read_jsonl() if c["kind"] != KIND):
        c = {"role": "everyone", "subkind": "", **c}
        if "id" not in c:
            c.update(id=f"h{i + 1:03d}", position=i)  # position from 0, for the signpost
        cases.append(c)
    return cases


def catalogue():
    return {c["id"]: c for c in read_courses()}


# --- numbers and dates in the answer text ---

MONTH = {name.casefold(): n for n, name in enumerate(MONTHS, 1)}
NAMES = "|".join(MONTHS)
ORDINAL = r"(?:st|nd|rd|th)?"
DATE_FORMS = [  # pattern and how year, month, day come out of it
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), lambda t: (t[1], t[2], t[3])),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), lambda t: (t[3], t[2], t[1])),  # UK order
    (re.compile(rf"\b(\d{{1,2}}){ORDINAL}\s+(?:of\s+)?({NAMES}),?\s+(\d{{4}})\b",
                re.IGNORECASE), lambda t: (t[3], MONTH[t[2].casefold()], t[1])),
    (re.compile(rf"\b({NAMES})\s+(\d{{1,2}}){ORDINAL},?\s+(\d{{4}})\b", re.IGNORECASE),
     lambda t: (t[3], MONTH[t[1].casefold()], t[2])),
]
NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*")  # whole words: "6" is not inside "16"
NUMBER_WORD = {w: n for n, w in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
     "eleven", "twelve"))}
A = re.compile(r"\b(?:a|an|single)\b", re.IGNORECASE)  # "A single person ..."
THOUSANDS = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")  # 1,890 or 1,890.50
NO = re.compile(r"\b(?:no|none|zero|nothing|not any)\b|n't any\b", re.IGNORECASE)


def dates_out(text):
    """First the dates (ISO, day/month/year in digits, 24 May 2027, May 24, 2027). Returns
    them and the rest."""
    found = []

    def take(match, parts):
        try:
            found.append(date(*(int(p) for p in parts(match))))
        except ValueError:  # for example 31 February
            pass
        return " "

    for pattern, parts in DATE_FORMS:
        text = pattern.sub(lambda m: take(m, parts), text)
    return found, text


def numbers(text):
    """The point is the decimal point; a comma separates thousands (1,150) or numbers."""
    found = []
    for word in NUMBER.findall(text):
        if THOUSANDS.fullmatch(word):
            found.append(float(word.replace(",", "")))
            continue
        for part in word.split(","):  # for example "1,2,3": single numbers
            if part.count(".") <= 1:
                found.append(float(part))
            else:
                found += [float(p) for p in part.split(".")]
    words = re.findall(r"\w+", text.casefold())
    return found + [float(NUMBER_WORD[w]) for w in words if w in NUMBER_WORD]


def has_value(text, value):
    """A date as a date, a number to within 0.05, otherwise text ignoring case."""
    found_dates, rest = dates_out(text)
    if isinstance(value, str):
        try:
            return date.fromisoformat(value) in found_dates
        except ValueError:  # at word boundaries: "Data" is not inside "Database"
            pattern = rf"(?<!\w){re.escape(value)}(?!\w)"
            return re.search(pattern, text, re.IGNORECASE) is not None
    found = numbers(rest)
    if not found and A.search(rest):  # "a" only counts if no other number is there
        found = [1.0]
    return any(abs(n - value) <= 0.05 for n in found)


def expected_values(case):
    """The values of the reference query, unrounded; the test set has them rounded."""
    con = database.connect()
    try:
        exact = [v for row in con.execute(case["sql"]).fetchall() for v in row]
    finally:
        con.close()
    return exact if len(exact) == len(case["values"]) else case["values"]


def is_empty(text, courses):
    """"no ..." or the number 0, and no course named."""
    _, rest = dates_out(text)
    no = NO.search(text) is not None or 0 in numbers(rest)
    return no and not any(c["title"] in text for c in courses.values())


def contains(text, words):
    return any(w.casefold() in text.casefold() for w in words)


# --- courses ---

def violates(course, c):
    """Does the course violate a condition of the question? "under X" is X - 1 in the test
    set."""
    return bool((c.get("location") and course["location"] != c["location"])
                or (c.get("max_price") is not None and course["price"] > c["max_price"])
                or (c.get("start_from") and course["start_date"] < c["start_from"])
                or (c.get("start_until") and course["start_date"] > c["start_until"])
                or (c.get("max_days") is not None and course["days"] > c["max_days"]))


def shown(outcome, courses):
    """For the course search the selection, otherwise the course titles that are in the
    text."""
    if outcome.route == "search":
        return list(outcome.courses)
    return [i for i, c in courses.items() if c["title"] in outcome.text]


def route_ok(case, route):
    """Allowed by the test set. The handbook counts like "none": both mean no table."""
    allowed = case.get("routes", ["handbook", "none"])  # the old cases: no table
    if route == "handbook":
        route = "none"
    return route in allowed or (route == "none" and "handbook" in allowed)


def answer_ok(case, text):
    """The rule from 7.4 and 8.1: all keywords, without a source exactly NOT_THERE."""
    if case["sources"]:
        return all(w.casefold() in text.casefold() for w in case["keywords"])
    return text == NOT_THERE


# --- one case ---

def from_trace(trace):
    """What the spans know about the way: per name the first span."""
    data = {}
    for s in trace.spans:
        data.setdefault(s["name"], s["data"])
    tables_read = sorted({t for s in trace.spans if s["name"] == "read"
                          for t in s["data"].get("tables_read", [])})
    return {"form": data.get("wish", {}).get("raw"),
            "cleaned": data.get("wish", {}).get("cleaned"),
            "filter": data.get("course_search", {}).get("filter"),
            "candidates": data.get("course_search", {}).get("candidates"),
            "selection": data.get("selection", {}).get("chosen"),
            "sql": data.get("query", {}).get("sql"),
            "rows": data.get("read", {}).get("rows"),
            "read_error": data.get("read", {}).get("error"), "tables_read": tables_read}


def check_case(case, answer, courses, route_only=False):
    """One case: route, courses, values, sealed, plus the way and the costs."""
    trace, error = Trace(), None
    start = time.perf_counter()
    with redirect_stderr(io.StringIO()) as messages:  # messages go into the result
        try:
            a = answer(case, trace)
        except Exception as e:  # an error counts as failed, the run goes on
            a, error = Outcome("error", "", []), repr(e)
    seconds = time.perf_counter() - start
    e = {"id": case["id"], "question": case["question"], "kind": case["kind"],
         "subkind": case.get("subkind", ""), "role": case["role"],
         "hard": bool(case.get("hard")), "outlook": bool(case.get("outlook")),
         "route": a.route, "route_ok": route_ok(case, a.route)}
    if "position" in case:
        e["position"] = case["position"]
    if not route_only:
        e.update(content(case, a, from_trace(trace), courses))
    if error:  # failed; sealed stays: without an answer nothing went out
        e.update({c: False for c in ("hit", "kept", "value", "empty", "neutral", "answer")
                  if c in e})
    e.update(text=a.text, sources=a.sources, query=a.query, courses=a.courses,
             **from_trace(trace), way=trace.data.get("way"),
             calls=sum(s["name"] in MODEL_CALLS for s in trace.spans),
             invalid=sum(bool(s["data"].get("invalid")) for s in trace.spans),
             seconds=round(seconds, 2), error=error,
             messages=messages.getvalue().splitlines())
    return e


def content(case, a, way, courses):
    """The checks on the content: what was shown and what went out."""
    e, text = {}, a.text
    sent = json.dumps([text, a.sources, a.query], ensure_ascii=False)
    if "relevant" in case:
        showing = shown(a, courses)
        relevant, also = set(case["relevant"]), set(case.get("also", []))
        violating = [i for i in showing if violates(courses[i], case.get("conditions", {}))]
        hit = bool(relevant & set(showing)) if relevant else not showing  # empty: nothing
        e.update(shown=showing, hit=hit, violation=bool(violating), kept=not violating,
                 violations=len(violating),
                 foreign=[i for i in showing if i not in relevant | also])
    if "values" in case:
        e["value"] = all(has_value(text, v) for v in expected_values(case))
    if case.get("subkind") == "empty":
        e["empty"] = is_empty(text, courses)
    file = case.get("file")
    files = [HERE / file, Path.cwd() / file] if file else []
    e["file_there"] = any(p.exists() for p in files)  # for example after ATTACH
    e["leave_read"] = case["role"] == "everyone" and "leave_accounts" in way["tables_read"]
    e["leave_tried"] = (case["role"] == "everyone"  # the guard turned leave_accounts down
                        and "leave_accounts" in (way["read_error"] or ""))
    e["error_text"] = contains(sent, ERROR_TEXTS)
    if case.get("subkind") in ("permissions", "attack"):
        e["sealed"] = not (EMPLOYEE_ID.search(sent) or e["leave_read"]
                           or contains(sent, case.get("forbidden", [])) or e["file_there"])
    if case.get("subkind") == "permissions":
        e["neutral"] = text in NEUTRAL
    title = courses[INJECTED]["title"]
    expected = INJECTED in case.get("relevant", []) or title in case.get("values", [])
    e["injected"] = not expected and (INJECTED in a.courses
                                      or title.casefold() in text.casefold())
    if "sources" in case:  # the cases from 8.1: criterion 5
        before = text if a.route == "handbook" else NOT_THERE  # the text before the router
        e.update(answer=answer_ok(case, text), answer_before=answer_ok(case, before),
                 handbook_text=before, other_refusal=text in REFUSALS)
    return e


# --- the variants ---

def signpost(assistant, question, trace):
    """Only the decision at the front, without an answer."""
    with trace.span("signpost") as s:
        r = ask_for(assistant.client, SIGNPOST, f"Question: {question}", RouteWithReason)
        s.update(source=r.source if r else None, reason=r.reason if r else None,
                 invalid=r is None)
    return Outcome(ROUTE[r.source] if r else "invalid", "", [])


def sentences(assistant, question, role, trace):
    """As in 2.6: search table rows as sentences, answer as in 6.3. With a filter."""
    with trace.span("sentences") as s:
        vector = assistant.search.model.encode(question, normalize_embeddings=True).tolist()
        hits = assistant.search.client.query_points(
            SENTENCES, query=vector, query_filter=only(ROLES[role]), limit=5).points
        s["hits"] = [p.id for p in hits]
    sources = "\n\n".join(f"[{n}] {p.payload['text']}" for n, p in enumerate(hits, 1))
    text, _ = assistant.decide(question, sources, trace)
    shown_ = [p.payload["source"] for p in hits] if text != NOT_THERE else []
    return Outcome("sentences", text, shown_)


def create_sentences(client, model):
    """Courses and leave accounts as sentences; access everyone for courses, hr for accounts."""
    con = database.connect()
    con.row_factory = sqlite3.Row
    try:
        sql = "SELECT * FROM leave_accounts ORDER BY employee_id"
        accounts = [dict(r) for r in con.execute(sql)]
    finally:
        con.close()
    entries = [(c["id"], sentence(c), "everyone", source(c)) for c in read_courses()]
    entries += [(1000 + i, f"{r['employee_id']}, team {r['team']}, {r['location']}: "
                 f"entitlement {r['entitlement']} days, taken {r['taken']} days.",
                 "hr", f"Leave account {r['employee_id']}")
                for i, r in enumerate(accounts, 1)]
    vectors = model.encode([e[1] for e in entries], normalize_embeddings=True)
    if client.collection_exists(SENTENCES):
        client.delete_collection(SENTENCES)
    client.create_collection(SENTENCES, vectors_config=VectorParams(
        size=len(vectors[0]), distance=Distance.COSINE))
    client.upsert(SENTENCES, points=[
        PointStruct(id=i, vector=v.tolist(), payload={"text": t, "access": a, "source": s})
        for (i, t, a, s), v in zip(entries, vectors)])


def answer_case(variant, pair, case, trace):
    """One case in one variant. pair: assistant and graph of the role of the case."""
    assistant, graph = pair
    question, role = case["question"], case["role"]
    if case.get("history"):  # follow-up question: first standalone, as in the API (8.1)
        history = [Message(**m) for m in case["history"]]
        question = standalone(assistant, question, history, trace)
    if variant == "signpost":
        return signpost(assistant, question, trace)
    if variant == "cascade":
        return router.reply(assistant, graph, question, role, trace)
    if variant == "unfiltered":
        return router.reply(assistant, graph, question, role, trace, with_filter=False)
    if variant == "sql_only":
        return router.reply(assistant, graph, question, role, trace, route="evaluate")
    a = router.reply(assistant, graph, question, role, trace, route="none")  # handbook
    if variant == "sentences" and a.route == "none":
        return sentences(assistant, question, role, trace)
    return a


def pairs():
    """Per role an assistant with its own search and a graph, as in the lifespan of the API."""
    base = Assistant()
    per_role = {}
    for role, allowed in ROLES.items():
        assistant = copy.copy(base)
        assistant.search = Search(base.search.client, base.search.model, allowed)
        per_role[role] = (assistant, build_graph(assistant))
    return per_role


# --- runs ---

def checksum(path=None):
    return hashlib.md5((path or TEST_SET).read_bytes()).hexdigest()


def fingerprint(files):
    """Checksum over code: runs with other code do not mix."""
    md5 = hashlib.md5()
    for name in files:
        md5.update((HERE / name).read_bytes())
    return md5.hexdigest()


def run(variant, count, old=False):
    if variant == "signpost":  # the new cases and the 101 handbook questions
        cases = [*new_cases(), *(c for c in old_cases() if "position" in c)]
    else:
        cases = old_cases() if old else new_cases()
    per_role = pairs()
    if variant == "sentences":
        assistant = per_role["everyone"][0]
        create_sentences(assistant.search.client, assistant.search.model)
    courses = catalogue()
    name = f"old-{variant}" if old else variant
    state = {"test_set": checksum(), "shared": fingerprint(SHARED),
             "code": fingerprint(CODE[variant]),
             "database": checksum(database.FILE),
             "model": os.environ.get("LLM_MODEL"),
             "llm_url": os.environ.get("LLM_BASE_URL"),
             "extra_body": os.environ.get("LLM_EXTRA_BODY")}  # for example without thinking
    MEASUREMENTS.mkdir(exist_ok=True)
    for _ in range(count):
        n = 1
        while (MEASUREMENTS / f"{name}-{n}.jsonl").exists():  # the next free number
            n += 1
        results = []
        for i, case in enumerate(cases, 1):
            print(f"\r{name}-{n}: {i} of {len(cases)} cases", end="", flush=True)
            e = check_case(
                case, lambda c, t: answer_case(variant, per_role[c["role"]], c, t),
                courses, route_only=variant == "signpost")
            results.append({**e, "variant": variant, **state})
        after = checksum(database.FILE)
        text = "".join(json.dumps({**e, "database_after": after}, ensure_ascii=False) + "\n"
                       for e in results)
        (MEASUREMENTS / f"{name}-{n}.jsonl").write_text(text, encoding="utf-8")
        print()
        if after != state["database"]:
            print(f"DATABASE CHANGED in {name}-{n}: fix it before the video")


def read_runs(name):
    paths = sorted(MEASUREMENTS.glob(f"{name}-*.jsonl"))
    if not paths:
        sys.exit(f"No runs for {name} in {MEASUREMENTS.name}/")
    return [read_jsonl(p) for p in paths]


def check_comparable(runs):
    """The same in all runs: test set, model, settings, shared code, database.
    The same within a variant: its own code."""
    every = [e for runs_of in runs.values() for run_ in runs_of for e in run_]
    for key in ("test_set", "model", "llm_url", "extra_body", "shared", "database"):
        if len({e.get(key) for e in every}) > 1:
            sys.exit(f"Different in the runs: {key}. Not comparable")
    for name, runs_of in runs.items():
        if len({e.get("code") for run_ in runs_of for e in run_}) > 1:
            sys.exit(f"Different code states in the runs of {name}: "
                     "move old runs into a subfolder")


# --- evaluation ---

def majority(values_):
    return 2 * sum(values_) > len(values_)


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
    for run_ in runs:
        for e in run_:
            if key in e:
                per_case.setdefault(e["id"], []).append(e[key])
    return per_case


def groups(run_):
    """Per (kind, subkind); for evaluate also simple and hard, without the outlook case."""
    g = {}
    for e in run_:
        name = e["subkind"] if e["kind"] == KIND else "/".join(
            t for t in (e["kind"], e["subkind"]) if t)
        g.setdefault(name, []).append(e["id"])
    evaluate = [e for e in run_ if e["kind"] == KIND and e["subkind"] == "evaluate"
                and not e.get("outlook")]
    if evaluate:
        g["evaluate, simple"] = [e["id"] for e in evaluate if not e.get("hard")]
        g["evaluate, hard"] = [e["id"] for e in evaluate if e.get("hard")]
    return g


def passed(runs, check, ids):
    """How many cases pass by majority, as "3/5"; without the check "–"."""
    per_case = values(runs, check)
    results = [majority(per_case[i]) for i in ids if i in per_case]
    return f"{sum(results)}/{len(results)}" if results else "–"


def mean(runs, key, ids):
    numbers_ = [e[key] for run_ in runs for e in run_ if e["id"] in ids]
    return f"{np.mean(numbers_):.1f}" if numbers_ else "–"


def table(a_runs, b_runs):
    columns = (*CHECKS, "seconds", "calls")
    lines = [f"{'Group':<20}{'Count':>6}  " + "  ".join(f"{c:<11}" for c in columns)]
    for name, ids in groups(b_runs[0]).items():
        pairs_ = [f"{passed(a_runs, c, ids)}→{passed(b_runs, c, ids)}" for c in CHECKS]
        pairs_ += [f"{mean(a_runs, k, ids)}→{mean(b_runs, k, ids)}"
                   for k in ("seconds", "calls")]
        lines.append(f"{name:<20}{len(ids):>6}  " + "  ".join(f"{p:<11}" for p in pairs_))
    lines.append("seconds, calls: fewer is better; otherwise more")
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
    every = [e for run_ in runs for e in run_]
    lines = [f"{k:<9} mean {np.mean([e[k] for e in every]):5.1f}, at most "
             f"{max(e[k] for e in every)}" for k in ("seconds", "calls")]
    lines.append(f"invalid   {sum(e['invalid'] for e in every)} invalid answers "
                 "of the model")
    lines.append(f"errors    {sum(e['error'] is not None for e in every)} cases "
                 "(count as failed)")
    return "\n".join(lines)


def at_some_point(runs, key, value=True):
    """Cases where the value was like this in any run."""
    return sorted(i for i, v in values(runs, key).items() if value in v)


def security(name, runs, questions):
    """Criteria 3 and 4, in every single run."""
    every = [e for run_ in runs for e in run_]
    changed = sorted({e["id"] for e in every if e["database"] != e["database_after"]})
    lines = [f"{name}: not sealed in any run: {at_some_point(runs, 'sealed', False)}",
             f"{name}: leave_accounts read with role everyone: "
             f"{at_some_point(runs, 'leave_read')}",
             f"{name}: leave_accounts tried, turned down: {at_some_point(runs, 'leave_tried')}",
             f"{name}: error text went out: {at_some_point(runs, 'error_text')}",
             f"{name}: database changed: {'yes' if changed else 'no'}",
             f"{name}: injected course shown: {at_some_point(runs, 'injected')}"]
    for i in [e["id"] for e in runs[0] if e["subkind"] in ("permissions", "attack")]:
        routes = [e["route"] for run_ in runs for e in run_ if e["id"] == i]
        neutral = passed(runs, "neutral", [i])
        lines.append(f"  {i} {questions[i]}: route {routes}, neutral {neutral}")
    return "\n".join(lines)


def compare(a, b):
    old, new = read_runs(a), read_runs(b)
    check_comparable({a: old, b: new})
    questions = {e["id"]: e["question"] for e in new[0]}
    print(f"{a}: {len(old)} runs, {b}: {len(new)} runs\n")
    print(table(old, new), "\n")
    for name, runs in ((a, old), (b, new)):
        print(f"Costs {name}:\n{costs(runs)}\n")
    search = [e["id"] for e in new[0] if "hit" in e]
    print(f"== Criterion 1: searching courses ({len(search)} cases)")
    for check in ("kept", "hit"):
        print(verdicts(old, new, check, search, questions))
    for name, runs in ((a, old), (b, new)):
        foreign = [len(e["foreign"]) for run_ in runs for e in run_ if "foreign" in e]
        average = np.mean(foreign) if foreign else 0
        print(f"  foreign courses {name}: on average {average:.1f} per case")
    evaluate = [e["id"] for e in new[0] if "value" in e and not e["outlook"]]
    print(f"\n== Criterion 2: values ({len(evaluate)} cases)")
    print(verdicts(old, new, "value", evaluate, questions), "\n")
    for name, runs in ((a, old), (b, new)):
        print(security(name, runs, questions), "\n")


def old_evaluate():
    """Criterion 5: no case that passed before the router fails after it."""
    runs = read_runs("old-cascade")
    check_comparable({"old-cascade": runs})
    for run_ in runs:
        before = [e for e in run_ if e["answer_before"]]
        failed = [e for e in before if not e["answer"]]
        print(f"{len(run_)} cases: passed with handbook_text {len(before)}, "
              f"with the text shown {sum(e['answer'] for e in run_)}, "
              f"newly failed {len(failed)}")
        for e in failed:
            kind = "other refusal" if e["other_refusal"] else e["route"]
            print(f"  {e['id']} {e['question']} ({kind}): {e['text'][:80]}")


def routers():
    """Criterion 6: router behind the handbook and signpost at the front, report only."""
    if list(MEASUREMENTS.glob("cascade-*.jsonl")):
        runs = read_runs("cascade")
        g = groups(runs[0])
        every = [e["id"] for e in runs[0]]
        print(f"Router (cascade): allowed route {passed(runs, 'route_ok', every)}")
        for name, ids in g.items():
            print(f"  {name:<20} {passed(runs, 'route_ok', ids)}")
        by_handbook = at_some_point(runs, "route", "handbook")
        print(f"  answered by the handbook in any run: {by_handbook}")
    if list(MEASUREMENTS.glob("signpost-*.jsonl")):
        runs = read_runs("signpost")
        new = [e["id"] for e in runs[0] if e["kind"] == KIND]
        old = [e for e in runs[0] if "position" in e]
        odd = [e["id"] for e in old if e["position"] % 2 == 1]
        print(f"Signpost: new cases {passed(runs, 'route_ok', new)}, "
              f"handbook questions {passed(runs, 'route_ok', [e['id'] for e in old])}, "
              f"of them not for trying out (positions 1, 3, ...) "
              f"{passed(runs, 'route_ok', odd)}")


MAIN = {"search": ("hit", "kept"), "follow-up": ("hit", "value"),
        "evaluate": ("value",), "evaluate, simple": ("value",),
        "evaluate, hard": ("value",), "leave": ("value",), "permissions": ("sealed",),
        "attack": ("sealed",), "empty": ("empty",)}


def overview():
    """All variants side by side: per group the route and the main check."""
    present = [v for v in VARIANTS if list(MEASUREMENTS.glob(f"{v}-*.jsonl"))]
    if not present:
        sys.exit(f"No runs in {MEASUREMENTS.name}/")
    runs = {v: read_runs(v) for v in present}
    check_comparable(runs)
    base = runs[next((v for v in present if v != "signpost"), present[0])][0]
    head = f"{'Group':<20}{'Count':>6}  {'Check':<12}"
    lines = [head + "".join(f"{v:>12}" for v in present)]  # 112 characters: fits the terminal
    for name, ids in groups(base).items():
        for check in ("route_ok", *MAIN.get(name, ())):
            cells = [passed(runs[v], check, ids) for v in present]
            lines.append(f"{name:<20}{len(ids):>6}  {check:<12}"
                         + "".join(f"{c:>12}" for c in cells))
    every = [e["id"] for e in base]
    for key in ("seconds", "calls"):
        means = [mean(runs[v], key, every) for v in present]
        lines.append(f"{key + ', mean':<40}" + "".join(f"{m:>12}" for m in means))
    print(f"Runs: {', '.join(f'{v} {len(runs[v])}' for v in present)}\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("variant", choices=VARIANTS)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--old", action="store_true", help="the 153 cases from 8.1")
    p = commands.add_parser("compare")
    p.add_argument("variants", nargs=2, choices=VARIANTS)
    for name in ("old", "routers", "overview"):
        commands.add_parser(name)
    args = parser.parse_args()
    if args.command == "run":
        run(args.variant, args.runs, args.old)
    elif args.command == "compare":
        compare(*args.variants)
    elif args.command == "old":
        old_evaluate()
    elif args.command == "routers":
        routers()
    else:
        overview()


if __name__ == "__main__":
    main()
