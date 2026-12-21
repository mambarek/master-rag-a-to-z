"""Lesson 4.10: generating context sentences (contextual retrieval).

A language model reads the surroundings of a chunk and writes one or two sentences that
place the chunk. This context sentence then stands in front of the chunk for the search,
and when delivering too if wanted.

Included: contexts.jsonl with the context sentences of the 178 chunks of structure 512,
generated automatically on 21 December 2026 with qwen3:8b through Ollama and not checked
by hand; some are weak. Instead of the chunk it holds only its checksum: if a law
changes, read_contexts() notices that the sentences no longer fit. Then generate anew.

Usage:
  uv run python context_sentences.py examples   # four context sentences from contexts.jsonl
  uv run python context_sentences.py show       # three chunks live, writes nothing
  uv run python context_sentences.py generate   # all 178, a file of its own per model
"""
import hashlib
import json
import os
import re
import sys
import textwrap
import time
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

import units as U  # also appends the folder from 4.9 to sys.path
from chunking import n_tokens

HERE = Path(__file__).resolve().parent
INCLUDED = HERE / "contexts.jsonl"
SURROUNDINGS = 2000  # tokens of surroundings: the prompt fits a context window of 4,096

SYSTEM = "You prepare chunks from British laws for a search."
# The document first, then the chunk: with the same beginning a provider can cache the
# prompt (prompt caching). With the surroundings per chunk the beginning is never the same.
TASK = """<document>
{document}
</document>
This chunk comes from the document above:
<chunk>
{chunk}
</chunk>
Place the chunk within the document in one or two short sentences, so that a search \
finds it more easily.
Answer only with these sentences."""

# Live run: three chunks of the Carer's Leave Regulations, the same as in
# with_frameworks.py context
SHOW = (("carers_leave.md", 3), ("carers_leave.md", 4), ("carers_leave.md", 5))
# from contexts.jsonl: three good ones (MPL reg. 4, WTR reg. 12, SSCBA s. 157) and a weak
# one (SSCBA s. 163: it talks about "the chunk" instead of placing it)
EXAMPLES = (("maternity_leave.md", 4), ("working_time.md", 19), ("sick_pay.md", 8),
            ("sick_pay.md", 13))


def chunks(texts: dict) -> list[tuple[str, int, str, str]]:
    """(file, number, header line, body) of the chunks of structure 512, as in units.py."""
    return [(source, no, p.header, p.text) for source, text in texts.items()
            for no, p in enumerate(U.provision_parts(text, 512))]


def surroundings(text: str, chunk: str, limit=SURROUNDINGS) -> str:
    """The lines around the chunk, alternately one before and one after, as long as they
    fit the limit. If a line does not fit, that side stops: no gaps. The line of the law
    always stands in front."""
    lines = text.splitlines()
    law = next(x for x in lines if x.startswith("# "))
    words = chunk.split()
    # the whole chunk, word for word, with any whitespace in between: provisions with the
    # same beginning are not mixed up this way
    found = re.search(r"\s+".join(map(re.escape, words)), text)
    if not found:
        raise ValueError(f"Chunk not found: {' '.join(words[:8])}")
    a = text.count("\n", 0, found.start())  # first line of the chunk
    b = text.count("\n", 0, found.end())    # last line
    tokens = sum(n_tokens(x) for x in lines[a:b + 1])
    if tokens > limit:  # the chunk alone is too long already
        return f"{law}\n…\n{chunk}"
    up, down, go_up, go_down = a - 1, b + 1, True, True
    while go_up or go_down:
        if go_up:
            if up >= 0 and tokens + n_tokens(lines[up]) <= limit:
                tokens, up = tokens + n_tokens(lines[up]), up - 1
            else:
                go_up = False
        if go_down:
            if down < len(lines) and tokens + n_tokens(lines[down]) <= limit:
                tokens, down = tokens + n_tokens(lines[down]), down + 1
            else:
                go_down = False
    part = "\n".join(lines[up + 1:down])
    return part if up < 0 else f"{law}\n…\n{part}"


def checksum(chunk: str) -> str:
    """The first 12 characters of SHA-1: if the chunk changes, the sum changes."""
    return hashlib.sha1(chunk.encode("utf-8")).hexdigest()[:12]


def context_sentence(client, model: str, extra: dict, document: str, chunk: str):
    """One call of the language model → (context sentence, seconds)."""
    start = time.time()
    answer = client.chat.completions.create(
        model=model, temperature=0, max_tokens=200, extra_body=extra,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": TASK.format(document=document, chunk=chunk)}])
    choice = answer.choices[0]
    # if the model thinks: remove the thinking, even if it did not finish
    text = re.sub(r"<think>.*?(</think>|$)", "", choice.message.content or "", flags=re.S)
    sentence = " ".join(text.split())
    if not sentence:
        raise RuntimeError(f"Empty answer from {model}. Is it thinking? Then set "
                           "LLM_EXTRA_BODY in .env (README).")
    if choice.finish_reason == "length":  # cut off at max_tokens: make it visible
        sentence += " …"
    return sentence, time.time() - start


def read_contexts(file: Path, texts: dict) -> dict[tuple[str, int], str]:
    """(file, number) → context sentence. Stops if a sentence no longer fits its chunk or
    a chunk has none."""
    sums = {(source, no): checksum(body) for source, no, _, body in chunks(texts)}
    contexts = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        if sums.get((x["source"], x["no"])) != x["checksum"]:
            raise SystemExit(f"{file.name}: the context sentence for {x['source']} "
                             f"no. {x['no']} no longer fits the chunk. Generate anew: "
                             "context_sentences.py generate")
        contexts[x["source"], x["no"]] = x["context"]
    missing = sorted(sums.keys() - contexts.keys())
    if missing:
        source, no = missing[0]
        raise SystemExit(f"{file.name}: the context sentence for {source} no. {no} is "
                         f"missing (missing in all: {len(missing)}). Generate anew: "
                         "context_sentences.py generate")
    return contexts


def file_name(model: str) -> str:
    """"qwen3:8b" → "contexts_qwen3-8b.jsonl": a file of its own per model."""
    return "contexts_" + re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-") + ".jsonl"


def language_model():
    """Client, model and extra settings from LLM_* (file .env), as in 3.3."""
    from openai import OpenAI

    load_dotenv()
    if not (os.getenv("LLM_BASE_URL") and os.getenv("LLM_MODEL")):
        raise SystemExit("LLM_BASE_URL and LLM_MODEL are missing: please enter them in "
                         ".env (README).")
    client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                    api_key=os.environ.get("LLM_API_KEY", "local"))
    extra = json.loads(os.environ.get("LLM_EXTRA_BODY", "{}"))
    return client, os.environ["LLM_MODEL"], extra


def generate(texts: dict, client, model: str, extra: dict, target: Path,
             output=print) -> int:
    """Context sentences for all chunks into target, line by line. After an interruption
    it goes on with the missing ones; sentences of another model are never mixed in."""
    done = set()
    if target.exists():
        for x in map(json.loads, target.read_text(encoding="utf-8").splitlines()):
            if x["model"] != model:
                raise SystemExit(f"{target.name} holds sentences of {x['model']}, not of "
                                 f"{model}. Please use a file of its own.")
            done.add((x["source"], x["no"]))
    new = 0
    with target.open("a", encoding="utf-8") as out:
        for source, no, _, body in chunks(texts):
            if (source, no) in done:
                continue
            document = surroundings(texts[source], body)
            sentence, seconds = context_sentence(client, model, extra, document, body)
            out.write(json.dumps({"source": source, "no": no, "checksum": checksum(body),
                                  "context": sentence, "model": model,
                                  "created": date.today().isoformat()},
                                 ensure_ascii=False) + "\n")
            out.flush()  # straight to the operating system: a crash loses nothing
            new += 1
            output(f"{source:26}{no:4}{seconds:6.1f} s  {sentence[:42]}")
    return new


# ---------- Commands ----------
def blocks(texts: list[str], at_most=8, width=86) -> list[str]:
    """Every text wrapped; if all together is too long, the longest is shortened ("…")."""
    wrapped = [textwrap.wrap(t, width) for t in texts]
    while sum(map(len, wrapped)) > at_most:
        b = max(wrapped, key=len)
        b[-2:] = [textwrap.shorten(" ".join(b[-2:]), width, placeholder=" …")]
    return [line for b in wrapped for line in b]


def command_examples(texts: dict) -> list[str]:
    contexts = read_contexts(INCLUDED, texts)
    header_of = {(source, no): h for source, no, h, _ in chunks(texts)}
    return blocks([f"{U.short(header_of[c])}: {contexts[c]}" for c in EXAMPLES])


def show(texts: dict, client, model: str, extra: dict) -> list[str]:
    """Three chunks live; writes nothing."""
    every = {(source, no): (h, body) for source, no, h, body in chunks(texts)}
    lines = []
    for source, no in SHOW:
        h, body = every[source, no]
        document = surroundings(texts[source], body)
        sentence, seconds = context_sentence(client, model, extra, document, body)
        lines.append(f"{U.short(h)} ({seconds:.1f} s): {sentence}")
    return blocks(lines)


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    texts = U.read_laws()
    if command == "examples":
        print("\n".join(command_examples(texts)))
    elif command == "show":
        print("\n".join(show(texts, *language_model())))
    elif command == "generate":
        client, model, extra = language_model()
        target = HERE / file_name(model)
        new = generate(texts, client, model, extra, target)
        print(f"{new} context sentences new in {target.name}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
