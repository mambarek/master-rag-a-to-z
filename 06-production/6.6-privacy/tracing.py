"""New in 6.3: tracing by hand. A trace records what happens during one request.

New in 6.6: before saving, the personal data of the question is masked everywhere in the
trace; if the detection did not run, question and answer are left out completely. Only your
own user can read the file, and clean_up deletes traces after 30 days.
"""
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from personal_data import items_from, mask_all, unchecked

TRACES = Path(__file__).with_name("traces.jsonl")  # one trace per line
EXPIRY_DAYS = 30  # New in 6.6: how long a trace is kept
LOCK = threading.Lock()  # New in 6.6: never append and rewrite at the same time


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
        self.findings = None  # New in 6.6: personal data of the question, None = not checked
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
        """Appends the trace as one line to traces.jsonl. New in 6.6: masked."""
        content = {**self.data, "spans": self.spans}
        if self.findings is None:
            content = unchecked(content)
        else:
            items = items_from(self.data.get("question", ""), self.findings)
            content = mask_all(content, items)
        duration = self.ms() if self.end_ms is None else self.end_ms
        line = {"trace_id": self.id, "time": self.time, "duration_ms": duration, **content}
        with LOCK, open_private(TRACES, "a") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")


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
