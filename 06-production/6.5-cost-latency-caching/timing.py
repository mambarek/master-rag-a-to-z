"""New in 6.5: where the time in the model goes. Asks the model like the assistant does, but
through Ollama's own interface: that one returns the timings as well (in nanoseconds).

uv run python timing.py "How many days of annual leave do I get per year?"
uv run python timing.py "…" --again              the same request once more, right away
uv run python timing.py "…" --timestamp top      with date and time before the rules
uv run python timing.py "…" --usage              through the OpenAI package: cached tokens
uv run python timing.py --test-set               median over all questions of the test set
"""
import argparse
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx

TEST_SET = Path(__file__).with_name("test_set.jsonl")
HEADER = (f"{'':10} {'Load':>6} {'Read':>6} {'Prompt':>7} {'Cached':>9} "
          f"{'Write':>9} {'Answer':>7} {'ms/token':>8}")


def ollama_url(base_url):
    """http://localhost:11434/v1 becomes http://localhost:11434: without the OpenAI part."""
    url = base_url.rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def native(parameters):
    """The same request as in the assistant, in the form of the Ollama interface.
    think: False matches reasoning_effort none. Other options reload the model."""
    return {"model": parameters["model"], "messages": parameters["messages"],
            "stream": False, "think": False,
            "format": parameters["response_format"]["json_schema"]["schema"],
            "options": {"temperature": parameters["temperature"]}}


def ask_native(parameters):
    url = ollama_url(os.environ["LLM_BASE_URL"]) + "/api/chat"
    try:
        answer = httpx.post(url, json=native(parameters), timeout=600)
    except httpx.ConnectError:
        raise SystemExit(f"timing.py needs Ollama, not reachable: {url}")
    answer.raise_for_status()
    return answer.json()


def breakdown(d):
    """Ollama's timing fields in milliseconds and tokens."""
    write_ms = d["eval_duration"] / 1e6
    return {"load_ms": d["load_duration"] / 1e6,
            "prompt": d["prompt_eval_count"],
            "cached": d.get("prompt_eval_cached_count") or 0,
            "read_ms": d["prompt_eval_duration"] / 1e6,
            "answer_tokens": d["eval_count"],
            "write_ms": write_ms,
            "ms_per_token": write_ms / d["eval_count"] if d["eval_count"] else 0,
            "total_ms": d["total_duration"] / 1e6}


def with_timestamp(rules, where, now):
    """One sentence with date and time, at the top or at the end of the rules."""
    stamp = f"Today is {now.day} {now:%B %Y, %H:%M:%S}."
    return f"{stamp}\n{rules}" if where == "top" else f"{rules}\n{stamp}"


def row(name, t):
    return (f"{name:10} {t['load_ms']:>6,.0f} {t['read_ms']:>6,.0f} "
            f"{t['prompt']:>7,} {t['cached']:>9,} "
            f"{t['write_ms']:>9,.0f} {t['answer_tokens']:>7} "
            f"{t['ms_per_token']:>8.1f}")


def summary(rows):
    """Median per question over all questions; the model's share of the total."""
    def median(field):
        return statistics.median(r[field] for r in rows)

    def sec(ms):
        return f"{ms / 1000:.2f} s"

    total = statistics.median(r["search_ms"] + r["total_ms"] for r in rows)
    share = sum(r["total_ms"] for r in rows) / sum(r["search_ms"] + r["total_ms"]
                                                     for r in rows)
    return "\n".join([
        f"{len(rows)} questions, median per question:",
        f"{'Search and reranker':<20} {sec(median('search_ms'))}",
        f"{'Load':<20} {sec(median('load_ms'))}",
        f"{'Read':<20} {sec(median('read_ms'))}  ({median('prompt'):,.0f} tokens, "
        f"{median('cached'):,.0f} of them cached)",
        f"{'Write':<20} {sec(median('write_ms'))}  "
        f"({median('answer_tokens'):,.0f} tokens, "
        f"{median('ms_per_token'):.1f} ms per token)",
        f"{'Total':<20} {sec(total)}  (the model: {share:.0%} of the time)"])


def searched(assistant, question):
    """Search and reranker as in the assistant, with the time in ms."""
    from assistant import numbered

    start = time.perf_counter()
    chunks = assistant.find(question)
    return numbered(chunks), (time.perf_counter() - start) * 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--again", action="store_true", help="the same request twice")
    parser.add_argument("--timestamp", choices=("top", "end"))
    parser.add_argument("--usage", action="store_true", help="ask through the OpenAI package")
    parser.add_argument("--test-set", action="store_true", help="median over the test set")
    args = parser.parse_args()
    from assistant import RULES, Assistant

    assistant = Assistant()
    if args.test_set:
        cases = [json.loads(line) for line in TEST_SET.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        rows = []
        for n, case in enumerate(cases, 1):
            sources, search_ms = searched(assistant, case["question"])
            raw = ask_native(assistant.parameters(case["question"], sources))
            rows.append({"search_ms": search_ms, **breakdown(raw)})
            print(f"\r{n} of {len(cases)} questions", end="", flush=True)
        print()
        print(summary(rows))
        return
    question = " ".join(args.question) or "How many days of annual leave do I get per year?"
    sources, search_ms = searched(assistant, question)
    parameters = assistant.parameters(question, sources)
    print(f"Question: {question}")
    if args.usage:  # this way you see it with a provider in the cloud as well
        usage = assistant.client.chat.completions.create(**parameters).usage
        details = usage.prompt_tokens_details
        print(f"prompt_tokens {usage.prompt_tokens}, "
              f"cached_tokens {details.cached_tokens if details else None}, "
              f"completion_tokens {usage.completion_tokens}")
        return
    print(f"Search and reranker: {search_ms / 1000:.1f} s")
    print("In the model, times in ms:")
    print(HEADER)
    print(row("first", breakdown(ask_native(parameters))))
    if args.again:
        print(row("again", breakdown(ask_native(parameters))))
    if args.timestamp:
        rules = with_timestamp(RULES, args.timestamp, datetime.now())
        changed = {**parameters, "messages": [{"role": "system", "content": rules},
                                              parameters["messages"][1]]}
        print(row(f"time {args.timestamp}", breakdown(ask_native(changed))))


if __name__ == "__main__":
    main()
