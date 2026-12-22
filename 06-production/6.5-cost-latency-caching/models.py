"""New in 6.5: smaller models through the gate from 6.3. The chunks are searched once and
used the same way for all models. After each model it is unloaded.

uv run python models.py qwen3:8b qwen3:4b-instruct-2507-q4_K_M qwen3:1.7b
uv run python models.py --raw qwen3:4b-instruct-2507-q4_K_M 12   read one raw answer
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import httpx
from pydantic import ValidationError

from assistant import NOT_THERE, Answer, Assistant, numbered, supported
from gate import contains
from measure_cache import TEST_SET, load_jsonl, load_reference, passed, progress, shorten
from timing import ask_native, ollama_url

MEASUREMENT = Path(__file__).with_name("models.jsonl")  # one line per model and question
HEADER = (f"{'':30}{'passed':>9}  {'wrong':>6}  {'ms per':>6}  {'median':>7}  "
          f"{'vs. the reference':>18}",
          f"{'':30}{'':9}  {'form':>6}  {'token':>6}  {'':7}  "
          f"{'better':>7} {'worse':>10}")


def grade(case, raw, sources):
    """As in the gate, plus: is the content right, even if the form does not fit?"""
    is_supported = supported(raw.evidence, sources)
    text = raw.answer if raw.in_handbook and is_supported else NOT_THERE
    content = (bool(case["sources"]) and raw.in_handbook
               and all(contains(raw.answer, k) for k in case["keywords"]))
    return {"supported": is_supported, "text": text, "passed": passed(case, text),
            "content": content, "wrong_form": content and not is_supported}


def summarize(rows, reference):
    """Per model: passed, wrong form, ms per token, median time, changes."""
    return {"passed": sum(r["passed"] for r in rows), "questions": len(rows),
            "wrong_form": sum(r["wrong_form"] for r in rows),
            "ms_per_token": statistics.median(r["ms_per_token"] for r in rows),
            "median_s": statistics.median(r["seconds"] for r in rows),
            "better": sum(r["passed"] and not reference[r["question"]]["answer"]
                          for r in rows),
            "worse": sum(not r["passed"] and reference[r["question"]]["answer"]
                         for r in rows)}


def worse_numbers(rows, reference):
    """The numbers of the questions the reference passed and the model did not: for --raw."""
    return [r["number"] for r in rows
            if not r["passed"] and reference[r["question"]]["answer"]]


def numbers_line(numbers):
    return shorten(f"  worse: {', '.join(map(str, numbers))}")


def table_row(model, s):
    return (f"{model:30}{s['passed']:>6}/{s['questions']:<2}  {s['wrong_form']:>6}  "
            f"{s['ms_per_token']:>6.1f}  {s['median_s']:>5.1f} s  "
            f"{s['better']:>7} {s['worse']:>10}")


def ollama(path):
    return ollama_url(os.environ["LLM_BASE_URL"]) + path


def available():
    url = ollama("/api/tags")
    try:
        return {m["name"] for m in httpx.get(url).json()["models"]}
    except httpx.ConnectError:
        raise SystemExit(f"models.py needs Ollama, not reachable: {url}")


def unload(model):
    """Like ollama stop, only through the interface: works with Ollama in a container too."""
    httpx.post(ollama("/api/generate"), json={"model": model, "keep_alive": 0}, timeout=60)


def stop_all():
    """Only one language model in memory: stop all running models."""
    for m in httpx.get(ollama("/api/ps")).json()["models"]:
        unload(m["name"])


def measure(model, assistant, cases, searched):
    rows = []
    for n, (case, (sources, search_s)) in enumerate(zip(cases, searched), 1):
        parameters = {**assistant.parameters(case["question"], sources), "model": model}
        d = ask_native(parameters)
        try:
            raw = Answer.model_validate_json(d["message"]["content"])
        except ValidationError:  # as in the assistant: when in doubt, not there
            raw = Answer(evidence=[], in_handbook=False, answer="")
        rows.append({"model": model, "number": n, "question": case["question"],
                     "kind": case["kind"], "raw": raw.model_dump(),
                     **grade(case, raw, sources),
                     "tokens": d["eval_count"],
                     "ms_per_token": d["eval_duration"] / 1e6 / max(d["eval_count"], 1),
                     "seconds": search_s + d["total_duration"] / 1e9})
        progress(n, len(cases))
    return rows


def show_raw(model, number):
    for r in load_jsonl(MEASUREMENT):
        if r["model"] == model and r["number"] == number:
            print(shorten(f"Question {number}: {r['question']}"))
            print(shorten(f"evidence:    {r['raw']['evidence']}"))
            print(f"in_handbook: {r['raw']['in_handbook']}")
            print(shorten(f"answer:      {r['raw']['answer']}"))
            supported_text = "yes" if r["supported"] else "no"
            print(shorten(f"supported: {supported_text} → shown: {r['text']}"))
            return
    raise SystemExit(f"Not in {MEASUREMENT.name}: {model} question {number}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("--raw", nargs=2, metavar=("MODEL", "NUMBER"))
    args = parser.parse_args()
    if args.raw:
        show_raw(args.raw[0], int(args.raw[1]))
        return
    reference = load_reference()
    missing = [m for m in args.models if m not in available()]
    if missing:
        raise SystemExit(f"Pull first: ollama pull {' '.join(missing)}")
    cases = load_jsonl(TEST_SET)
    assistant = Assistant()
    searched = []
    for case in cases:  # search once, the same for all models
        start = time.perf_counter()
        sources = numbered(assistant.find(case["question"]))
        searched.append((sources, time.perf_counter() - start))
    stop_all()
    everything = []
    for model in args.models:
        ask_native({**assistant.parameters("Test", "[1] Test"), "model": model})  # load
        everything += measure(model, assistant, cases, searched)
        unload(model)
    MEASUREMENT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                   for r in everything), encoding="utf-8")
    print(*HEADER, sep="\n")
    for model in args.models:
        rows = [r for r in everything if r["model"] == model]
        print(table_row(model, summarize(rows, reference)))
        if numbers := worse_numbers(rows, reference):
            print(numbers_line(numbers))


if __name__ == "__main__":
    main()
