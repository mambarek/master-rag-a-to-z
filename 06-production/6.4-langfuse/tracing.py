"""New in 6.3: tracing by hand. A trace records what happens during one request."""
import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

TRACES = Path(__file__).with_name("traces.jsonl")  # one trace per line


class Trace:
    """A trace: one request with its own ID, broken down into spans."""

    def __init__(self):
        self.id = str(uuid.uuid4())  # random, not from the content as in 6.2
        self.time = datetime.now().isoformat(timespec="seconds")
        self.data = {}  # what belongs to the whole request: question, role, answer
        self.spans = []
        self.depth = 0  # how deeply the next span is nested
        self.start = time.perf_counter()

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

    def save(self):
        """Appends the trace as one line to traces.jsonl."""
        line = {"trace_id": self.id, "time": self.time, "duration_ms": self.ms(),
                **self.data, "spans": self.spans}
        with TRACES.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
