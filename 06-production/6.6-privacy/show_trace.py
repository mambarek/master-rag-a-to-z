"""New in 6.3: shows a trace from traces.jsonl, every span with its duration and a time bar.

New in 6.6: spans after the answer (detecting, cache) fit on the bar as well; a line "after"
says how long they ran."""
import argparse
import json

from tracing import TRACES

WIDTH = 40  # this many characters make up the bar for the whole request


def find_trace(prefix):
    """The most recent trace whose ID starts like this; the start is enough, as with Git."""
    for line in reversed(TRACES.read_text(encoding="utf-8").splitlines()):
        trace = json.loads(line)
        if trace["trace_id"].startswith(prefix):
            return trace
    raise SystemExit(f"No trace with the ID {prefix}")


def bar(span, total):
    """Dots up to the start of the span, then one block per piece of its duration."""
    before = round(span["start_ms"] / total * WIDTH)
    duration = max(1, round(span["duration_ms"] / total * WIDTH))
    return "·" * before + "█" * duration


def end(trace):
    """New in 6.6: when the last span ends; that can be after the answer."""
    return max([trace["duration_ms"]] + [s["start_ms"] + s["duration_ms"] for s in trace["spans"]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("id", nargs="?", default="", help="trace ID or its start")
    trace = find_trace(parser.parse_args().id)
    print(f"Trace {trace['trace_id']}, role {trace['role']}, {trace['time']}")
    print(f"Question: {trace['question']}")
    print(f"Answer:   {trace['answer']}")
    for span in trace["spans"]:
        name = "  " * span["depth"] + span["name"]
        print(f"{name:12}{span['duration_ms']:7.0f} ms  {bar(span, end(trace))}")
        for key, value in span["data"].items():
            if isinstance(value, list) and value:  # for example the chunks found
                print(f"{'':14}{key}:")
                for entry in value:
                    print(f"{'':16}- {entry}")
            else:
                print(f"{'':14}{key}: {value!r}")  # !r shows text in quotation marks
    print(f"{'total':12}{trace['duration_ms']:7.0f} ms")
    if end(trace) > trace["duration_ms"]:
        print(f"{'after':12}{end(trace) - trace['duration_ms']:7.0f} ms  (after the answer)")


if __name__ == "__main__":
    main()
