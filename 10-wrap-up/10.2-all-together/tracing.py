"""New in 6.3: tracing by hand. A trace records what happens during one request.

New in 6.6: before saving, the personal data of the question is masked everywhere in the
trace; if the detection did not run, question and answer are left out completely. Only your
own user can read the file, and clean_up deletes traces after 30 days.

New in 10.2: the trace knows the items from message and question (items). If the detection
did not run, only what is surely harmless stays (HARMLESS); everything else goes, including
fields that are only added later. Employee IDs are never in it in plain text.
"""
import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from personal_data import UNCHECKED, mask_all

TRACES = Path(__file__).with_name("traces.jsonl")  # one trace per line
EXPIRY_DAYS = 30  # New in 6.6: how long a trace is kept
LOCK = threading.Lock()  # New in 6.6: never append and rewrite at the same time
# New in 10.2: keys whose texts may stay even without a check
HARMLESS = frozenset({"name", "role", "route", "way", "source", "reason", "kinds", "kind",
                      "found", "chunk", "id", "trace_id", "time"})
EMPLOYEE_ID = re.compile(r"E-\d{4}")  # as in measure.py from 8.2


def open_private(path, mode):
    """New in 6.6: opens the file so that only your own user can read it."""
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode == "a" else os.O_TRUNC)
    fd = os.open(path, flags, 0o600)
    os.fchmod(fd, 0o600)  # also an older file with other permissions
    return os.fdopen(fd, mode, encoding="utf-8")


def rewrite(path, lines):
    """New in 6.6: writes the file anew, first next to it, then replaced in one step.
    If the program stops halfway, the old file stays whole."""
    new = path.with_name(path.name + ".new")
    with open_private(new, "w") as file:
        file.write("".join(line + "\n" for line in lines))
    os.replace(new, path)


class Trace:
    """A trace: one request with its own ID, broken down into spans."""

    def __init__(self):
        self.id = str(uuid.uuid4())  # random, not from the content as in 6.2
        self.time = datetime.now().isoformat(timespec="seconds")
        self.data = {}  # what belongs to the whole request: question, role, answer
        self.spans = []
        self.depth = 0  # how deeply the next span is nested
        self.start = time.perf_counter()
        self.items = None  # New in 10.2: (kind, wording) from message and question,
                           # None = not checked
        self.end_ms = None  # New in 6.6: when the answer was finished

    def ms(self):
        """Milliseconds since the start of the request."""
        return round((time.perf_counter() - self.start) * 1000, 1)

    @contextmanager
    def span(self, name):
        """A span: one step of the request with start, duration and data of its own."""
        entry = {"name": name, "depth": self.depth, "start_ms": self.ms(), "data": {}}
        self.spans.append(entry)
        self.depth += 1
        try:
            yield entry["data"]  # here the code in the with block runs
        except Exception as error:
            entry["data"]["error"] = repr(error)  # errors belong in the trace, too
            raise
        finally:
            self.depth -= 1
            entry["duration_ms"] = round(self.ms() - entry["start_ms"], 1)

    def finish(self):
        """New in 6.6: the answer has reached the user. What runs afterwards (detecting,
        cache) no longer counts towards the duration of the request."""
        if self.end_ms is None:
            self.end_ms = self.ms()

    def save(self):
        """Appends the trace as one line to traces.jsonl. New in 6.6: masked.
        New in 10.2: in an emergency only what is harmless, and never an employee ID."""
        content = {**self.data, "spans": self.spans}
        if self.items is None:
            content = emergency(content)
        else:
            content = mask_all(content, self.items)
        content = without_employee_ids(content)
        duration = self.ms() if self.end_ms is None else self.end_ms
        line = {"trace_id": self.id, "time": self.time, "duration_ms": duration, **content}
        with LOCK, open_private(TRACES, "a") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")


def emergency(value, harmless=False):
    """New in 10.2: without a check no text stays in plain text, except under a key from
    HARMLESS, also further down. Numbers, truth values and None stay."""
    if isinstance(value, str):
        return value if harmless else UNCHECKED
    if isinstance(value, list):
        return [emergency(v, harmless) for v in value]
    if isinstance(value, dict):
        return {k: emergency(v, harmless or k in HARMLESS) for k, v in value.items()}
    return value


def without_employee_ids(value):
    """New in 10.2: every employee ID replaced by <EMPLOYEE_ID>, however deep it is."""
    if isinstance(value, str):
        return EMPLOYEE_ID.sub("<EMPLOYEE_ID>", value)
    if isinstance(value, list):
        return [without_employee_ids(v) for v in value]
    if isinstance(value, dict):
        return {k: without_employee_ids(v) for k, v in value.items()}
    return value


def recent(line, limit):
    """New in 6.6: is the trace younger than the limit? An unreadable line, cut off while
    writing for example, counts as old: it must not hold up the clean-up."""
    try:
        return datetime.fromisoformat(json.loads(line)["time"]) >= limit
    except (ValueError, KeyError, TypeError):
        return False


def traces(count):
    return "1 trace" if count == 1 else f"{count} traces"


def clean_up(now=None):
    """New in 6.6: deletes traces older than EXPIRY_DAYS. Returns the number."""
    limit = (now or datetime.now()) - timedelta(days=EXPIRY_DAYS)
    with LOCK:
        if not TRACES.exists():
            return 0
        lines = [line for line in TRACES.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        keep = [line for line in lines if recent(line, limit)]
        if len(keep) < len(lines):
            rewrite(TRACES, keep)
        return len(lines) - len(keep)
