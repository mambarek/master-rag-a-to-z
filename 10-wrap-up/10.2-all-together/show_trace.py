"""New in 6.3: shows a trace from traces.jsonl, every span with its duration and a time bar.

New in 6.6: spans after the answer (detecting, cache) fit on the bar as well; a line "after"
says how long they ran.

New in 6.7: the reranker's candidates as a table with all ranks, plus the model's tokens.

New in 10.2: the head shows the message as the user wrote it, the route and the way; long
lines are wrapped."""
import argparse
import json
import textwrap

from tracing import TRACES

WIDTH = 40  # this many characters make up the bar for the whole request
COLUMNS = ("dense", "keywords", "mix", "reranker")  # New in 6.7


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


def cell(rank_score):
    """New in 6.7: rank and score in one column, "–" where there is no rank."""
    rank, score = rank_score
    score = "" if score is None else f"{score:.2f}"
    return f"{'–' if rank is None else rank:>3} {score:>6}"


def candidate_table(span):
    """New in 6.7: one line per candidate, a * at the chunks in the prompt."""
    data = span["data"]
    in_prompt = len(data["found"])
    lines = [f"{'Place':6}{'Chunk':31}{'dense':>10} {'keywords':>10} {'mix':>10} "
             f"{'reranker':>10}"]
    for place, c in enumerate(data["candidates"], 1):
        name = c["chunk"] if len(c["chunk"]) <= 30 else c["chunk"][:29] + "…"
        columns = " ".join(cell(c[x]) for x in COLUMNS)
        star = "*" if place <= in_prompt else " "
        lines.append(f"{star}{place:>2}   {name:31}{columns}")
    return lines


def tokens(data):
    """New in 6.7: one line for the tokens; from the prompt cache they are unknown."""
    if data["prompt_tokens"] is None:
        return "Tokens: unknown (answer from the prompt cache)"
    prompt, answer = data["prompt_tokens"], data["completion_tokens"]
    return f"Tokens: {prompt} + {answer} (prompt + answer)"


def end(trace):
    """New in 6.6: when the last span ends; that can be after the answer."""
    return max([trace["duration_ms"]] + [s["start_ms"] + s["duration_ms"] for s in trace["spans"]])


def line(name, text):
    """New in 10.2: one line of the head, at most 86 characters, wrapped and indented."""
    return textwrap.wrap(f"{name + ':':10}{text}", 86, subsequent_indent=" " * 10)


def head(trace):
    """New in 10.2: message (only if it differs from the question), question, route with
    way. If it fails before the question or the answer, a dash stands there."""
    lines = [f"Trace {trace['trace_id']}, role {trace['role']}, {trace['time']}"]
    message = trace.get("message")
    if message and message != trace.get("question"):
        lines += line("Message", f"{message} (after {trace.get('history', 0)} messages)")
    lines += line("Question", trace.get("question", "–"))
    if trace.get("route"):
        way = f", way {trace['way']}" if trace.get("way") else ""
        lines += line("Route", trace["route"] + way)
    return lines + line("Answer", trace.get("answer", "–"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("id", nargs="?", default="", help="trace ID or its start")
    trace = find_trace(parser.parse_args().id)
    print("\n".join(head(trace)))
    for span in trace["spans"]:
        name = "  " * span["depth"] + span["name"]
        print(f"{name:12}{span['duration_ms']:7.0f} ms  {bar(span, end(trace))}")
        for key, value in span["data"].items():
            if key == "candidates" and span["name"] == "reranker":  # New in 6.7; in 10.2
                # only for the reranker: the course search from 8.2 only names the numbers here
                for line in candidate_table(span):
                    print(f"{'':4}{line}")
            elif key == "prompt_tokens":  # New in 6.7
                print(f"{'':14}{tokens(span['data'])}")
            elif key == "completion_tokens":
                continue  # already in the line with the tokens
            elif isinstance(value, list) and value:  # for example the chunks found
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
