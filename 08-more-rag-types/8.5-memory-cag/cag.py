"""New in 8.5: Cache-Augmented Generation (CAG). Instead of searching, the whole handbook of the
role is in the prompt, the question at the end. The server computes the same start only once.

uv run python cag.py "When are core hours?" "Is there a commuter benefit?"
uv run python cag.py --role hr "How long is the probation period?"
uv run python cag.py --question-first "When are core hours?"   the question before the handbook
uv run python cag.py --times 2 "When are core hours?"          the handbook twice
uv run python cag.py --times 2 --no-precheck "When …?"         what the server does then
"""
import argparse
import json
import os
import time

from assistant import ROLES, RULES, Assistant, numbered
from document import load_chunks

CONTEXT = 4096  # tokens, as set for Ollama in the README
ANSWER = 500  # room for the answer with evidence
CHARS_PER_TOKEN = 4.2  # measured: 4.25 for our handbook with qwen3; a little more careful
TRUNCATED = 0.75  # if the server reads less than this share of the estimate, it has truncated


def handbook(role="everyone", times=1, checked=True):
    """All chunks the role may read, in the order of the files. Here, and only here, the
    permissions work. With the check, the chunks in quarantine are missing, as in the search."""
    chunks = [c for c in load_chunks(checked=checked) if c.access in ROLES[role]]
    return chunks * times  # times=2 only to see what happens when it does not fit


def estimate(text):
    """A rough number of tokens, without asking the model."""
    return round(len(text) / CHARS_PER_TOKEN)


def check_length(sources):
    """Before: does everything fit into the context, with room for the answer? If not, don't ask."""
    estimated = estimate(RULES + sources)
    if estimated + ANSWER > CONTEXT:
        raise SystemExit(f"Does not fit into the context: estimated {estimated} tokens and "
                         f"{ANSWER} for the answer, context {CONTEXT}. Use the search.")
    return estimated


def prefix(sources):
    """What is the same before every question. The message in ask_model starts exactly so."""
    return f"Sources:\n\n{sources}\n\nQuestion: "


def from_cache(usage):
    """How many tokens the server did not compute again. Some servers do not report it."""
    details = usage.prompt_tokens_details
    return (details.cached_tokens or 0) if details else 0


def one_token(assistant, message):
    """Let the server read the prompt and stop after one token. Measures only the reading."""
    start = time.perf_counter()
    response = assistant.client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": RULES},
                  {"role": "user", "content": message}],
        max_tokens=1,
        temperature=0,
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
    )
    return response.usage, time.perf_counter() - start


def warm_up(assistant, sources, estimated):
    """Send the start once. After that it is in the server's cache.
    If the server reports far fewer tokens than estimated, it has truncated without a word."""
    usage, seconds = one_token(assistant, prefix(sources))
    if usage.prompt_tokens < TRUNCATED * estimated:
        raise SystemExit(f"Truncated: the server only read {usage.prompt_tokens} of an "
                         f"estimated {estimated} tokens. Or your model counts differently: "
                         "then adjust CHARS_PER_TOKEN.")
    return usage.prompt_tokens, seconds


def answer(assistant, question, sources):
    """One question with the whole handbook. decide as before, plus time and cache."""
    start = time.perf_counter()
    text, _ = assistant.decide(question, sources)
    usage = assistant.usage
    return text, time.perf_counter() - start, usage.prompt_tokens, from_cache(usage)


def question_first(assistant, question, sources):
    """For comparison: the question before the handbook. Only the rules in front stay the same."""
    usage, seconds = one_token(assistant, f"Question: {question}\n\nSources:\n\n{sources}")
    return seconds, usage.prompt_tokens, from_cache(usage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--role", choices=ROLES, default="everyone")
    parser.add_argument("--times", type=int, default=1, help="the handbook this many times")
    parser.add_argument("--question-first", action="store_true")
    parser.add_argument("--no-precheck", action="store_true", help="only for showing")
    args = parser.parse_args()
    assistant = Assistant(with_search=False)  # the permissions work in handbook()
    chunks = handbook(args.role, args.times)
    sources = numbered(chunks)
    if args.no_precheck:
        estimated = estimate(RULES + sources)
    else:
        estimated = check_length(sources)
    print(f"Role {args.role}: {len(chunks)} chunks, estimated {estimated} tokens, "
          f"context {CONTEXT}")
    if args.question_first:
        for question in args.questions:
            seconds, tokens, cache = question_first(assistant, question, sources)
            print(f"\nQuestion first: {question}\n  read in {seconds:.1f} s, "
                  f"{cache} of {tokens} tokens from the cache")
        return
    tokens, seconds = warm_up(assistant, sources, estimated)
    print(f"Warm-up: {seconds:.1f} s, {tokens} tokens in the prompt")
    for question in args.questions:
        text, seconds, tokens, cache = answer(assistant, question, sources)
        print(f"\nQuestion: {question}\n  {seconds:.1f} s, {cache} of {tokens} tokens from the "
              f"cache\n  Answer: {text}")


if __name__ == "__main__":
    main()
