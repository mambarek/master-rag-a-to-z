# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "sentence-transformers==6.3.0", "openai==3.62.2",
#                 "python-dotenv==1.2.4", "tokenizers==0.23.3"]
# ///
"""Counting tokens and working out the context budget (lesson 2.5).

Usage in this folder: uv run budget.py count "Your question"
                      (or chunks, time, too-long, budget)
"""
import json
import os
import statistics
import sys
import textwrap
import time
import urllib.request
from pathlib import Path

# Python looks for modules in the folders of sys.path. We append the folder from 2.4
# and take the assistant from there, unchanged.
sys.path.append(str(Path(__file__).resolve().parent.parent / "2.4-answer"))
from load import load  # noqa: E402  (import only after the line above)
from rag import RULES, build_prompt, search  # noqa: E402

FOLDER = Path(__file__).resolve().parents[2] / "handbook"
EXCLUDED = {"purchasing.md"}  # contains an injected text, the topic of lesson 5.3
WINDOW = 4096  # this is how the README sets up Ollama; used if the server says nothing
RESERVE = 2500  # room for a long answer
MARK = "<<< The window is full here >>>"
WIDTH = 86  # characters per line, so that nothing wraps in the recording terminal
DETAILED = RULES.replace("Answer in at most two short sentences.", "Answer in detail.")
assert DETAILED != RULES, "The last rule in rag.py has changed."
LONG_QUESTION = ("Explain in detail all the rules on leave, travel, IT, offices, learning, "
                 "pay and probation, and working hours, each one separately with all "
                 "the numbers.")
EXAMPLE = "How many days of annual leave do I get?"
# other topics than EXAMPLE, otherwise the beginning comes from the server's cache
TIME_QUESTIONS = ["How do I book a meeting room?",
                  "Who pays for my train to the conference?",
                  "How do I get a new laptop?",
                  "Can I work from home?"]


def number(n):
    """4096 -> "4,096", with a comma as the thousands separator."""
    return f"{n:,}"


def connect():
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()  # variables from .env (lesson 1.2)
    return OpenAI(base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
                  api_key=os.environ.get("LLM_API_KEY", "local"))


def load_tokenizer():
    """The tokenizer of qwen3, already on your computer since lesson 1.3."""
    from tokenizers import Tokenizer

    return Tokenizer.from_pretrained("Qwen/Qwen3-8B")


def load_embedding_tokenizer():
    """The tokenizer of bge-m3, the embedding model from lesson 2.2."""
    from tokenizers import Tokenizer

    return Tokenizer.from_pretrained("BAAI/bge-m3")


def load_embed():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")
    return lambda texts: model.encode(texts, normalize_embeddings=True)


def handbook_sections():
    return [s for s in load(FOLDER) if s.source not in EXCLUDED]


def count_tokens(tokenizer, text):
    """The number of tokens in the text, without special tokens at the start or end."""
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def request(client, rules, prompt, **more):
    return client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": rules},
                  {"role": "user", "content": prompt}],
        temperature=0,
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
        **more,
    )


def measure_overhead(client, tokenizer, rules):
    """The chat template overhead: what the server counts on top of our texts."""
    read = request(client, rules, "x", max_tokens=1).usage.prompt_tokens
    return read - count_tokens(tokenizer, rules) - count_tokens(tokenizer, "x")


def read_window():
    """Asks Ollama how large the window of the loaded model is (like `ollama ps`).
    Other servers do not know this address; then the result is None."""
    base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").removesuffix("/v1")
    try:
        with urllib.request.urlopen(base + "/api/ps", timeout=5) as response:
            models = json.load(response)["models"]
    except (OSError, ValueError, KeyError):
        return None
    for m in models:
        if m.get("name") == os.environ.get("LLM_MODEL"):
            return m.get("context_length")
    return None


def window():
    size = read_window()
    if size is None:
        print("Note: the server does not report a window; "
              f"assuming {number(WINDOW)} tokens.")
        return WINDOW
    return size


def prompt_tokens(tokenizer, rules, prompt, overhead):
    return count_tokens(tokenizer, rules) + count_tokens(tokenizer, prompt) + overhead


def source_block(n, s):
    """One source block, exactly as build_prompt in rag.py writes it."""
    return f"[{n}] {s.source} – {s.title}\n{s.text}"


def parts(tokenizer, rules, question, hits):
    """Tokens per part. "Rest" is the heading and blank lines, so that the sum adds up."""
    sources = [count_tokens(tokenizer, source_block(n, s))
               for n, (_, s) in enumerate(hits, 1)]
    question_line = count_tokens(tokenizer, f"Question: {question}")
    whole = count_tokens(tokenizer, build_prompt(question, hits))
    rest = whole - sum(sources) - question_line
    return {"Rules": count_tokens(tokenizer, rules), "Sources": sources,
            "Question": question_line, "Rest": rest}


def fill(tokenizer, rules, question, hits, limit, overhead):
    """Takes the hits in order as long as the whole prompt fits within the limit."""
    chosen = []
    for h in hits:
        prompt = build_prompt(question, chosen + [h])
        if prompt_tokens(tokenizer, rules, prompt, overhead) > limit:
            break
        chosen.append(h)
    return chosen, hits[len(chosen):]


def pushed_out(tokenizer, rules, question, hits, size, keep=4):
    """Which sources are lost completely when the window fills up during the answer.
    This is how the log of Ollama 0.40 describes it: the first `keep` tokens stay, and the
    older half of the rest is discarded. Counted from position 0 of the prompt:
    3 tokens for the head of the system message, the rules, 5 tokens up to the user text."""
    end_discarded = keep + (size - 1 - keep) // 2
    heading = count_tokens(tokenizer, "Sources:\n\n")
    position = 3 + count_tokens(tokenizer, rules) + 5 + heading
    gone = []
    for n, (_, s) in enumerate(hits, 1):
        position += count_tokens(tokenizer, source_block(n, s))  # now: end of this source
        if position > end_discarded:
            break
        gone.append(n)
        position += count_tokens(tokenizer, "\n\n")
    return gone


def print_lines(buffer):
    """Prints every finished line, wrapped, and returns the line that has only begun."""
    lines = buffer.split("\n")
    for line in lines[:-1]:
        print(textwrap.fill(line, WIDTH, subsequent_indent="  "), flush=True)
    return lines[-1]


def stream_answer(client, rules, prompt, free, after=150, **more):
    """Shows the answer while it is being written. Ollama sends every token as a piece of
    its own, so the loop counts the pieces: after `free` pieces the window is full."""
    text, begun, pieces, end = "", "", 0, None
    for piece in request(client, rules, prompt, stream=True, **more):
        if not piece.choices:
            continue  # the last piece only brings the usage numbers
        if piece.choices[0].finish_reason:
            end = piece.choices[0].finish_reason  # "stop" or "length"
        new = piece.choices[0].delta.content
        if not new:
            continue
        pieces += 1
        if pieces == free:
            new += f"\n{MARK}\n"
        text += new
        begun = print_lines(begun + new)
        if pieces == free + after:
            break  # seen enough
    print_lines(begun + "\n")
    return text, pieces, 0 < free <= pieces, end


def notes():
    model = os.environ.get("LLM_MODEL", "")
    if not model.startswith("qwen3"):
        print(f"Note: counting uses the tokenizer of qwen3; {model} counts differently.")


def look_up(text, word):
    """Shows the lines with the word again in one piece, without the mark in between."""
    for line in text.replace(f"\n{MARK}\n", "").splitlines():
        if word in line:
            print(textwrap.fill(f"To look it up: {line.strip()}", WIDTH,
                                subsequent_indent="  "))


def count(client, question):
    """Where the tokens of the prompt from 2.4 go: counted here, checked by the server."""
    notes()
    tok = load_tokenizer()
    hits = search(question, handbook_sections(), load_embed())
    overhead = measure_overhead(client, tok, RULES)
    p = parts(tok, RULES, question, hits)
    print(f"{'Rules (system message)':<52}{p['Rules']:>6}")
    for n, ((_, s), tokens) in enumerate(zip(hits, p["Sources"]), 1):
        name = f"Source [{n}] {s.source} – {s.title}"
        print(f"{name[:51]:<52}{tokens:>6}")
    print(f"{'Question':<52}{p['Question']:>6}")
    print(f"{'Heading “Sources:” and blank lines':<52}{p['Rest']:>6}")
    print(f"{'Chat template overhead':<52}{overhead:>6}")
    prompt = build_prompt(question, hits)
    local = prompt_tokens(tok, RULES, prompt, overhead)
    response = request(client, RULES, prompt)
    print(f"Prompt: local {number(local)}, server {number(response.usage.prompt_tokens)}\n")
    print(textwrap.fill(response.choices[0].message.content.strip(), WIDTH))
    written = response.usage.completion_tokens
    print(f"\nAnswer {written} tokens. Together {number(local + written)} "
          f"of {number(window())} tokens in the window.")


def chunks(client):
    """How large our chunks are in tokens, and how many fit into the window."""
    notes()
    tok, sections = load_tokenizer(), handbook_sections()
    texts = [f"{s.title}: {s.text}" for s in sections]  # how bge-m3 reads them (2.2)
    for name, tokenizer in (("qwen3", tok), ("bge-m3", load_embedding_tokenizer())):
        numbers = [count_tokens(tokenizer, t) for t in texts]
        per = f"{sum(len(t) for t in texts) / sum(numbers):.1f}"
        median = f"{statistics.median(numbers):g}"
        print(f"Tokenizer of {name}: {len(numbers)} chunks, {min(numbers)} to "
              f"{max(numbers)} tokens, median {median}, {per} characters per token")
    files = [f for f in sorted(FOLDER.glob("*.md")) if f.name not in EXCLUDED]
    sizes = [count_tokens(tok, f.read_text(encoding="utf-8")) for f in files]
    print(f"Whole files: {min(sizes)} to {max(sizes)} tokens, "
          f"together {number(sum(sizes))}")
    overhead = measure_overhead(client, tok, RULES)
    size = window()
    everything = [(0.0, s) for s in sections]  # like search hits: (score, section)
    fit, _ = fill(tok, RULES, EXAMPLE, everything, size - 200, overhead)
    print(f"With {number(size)} tokens and 200 for the answer, {len(fit)} "
          f"of {len(sections)} chunks fit.")


def timing(client):
    """Reading three chunks and all chunks. What the server already knows, it does not read
    again (cache, more on this in lesson 8.5); so each line says how much was new."""
    sections, embed = handbook_sections(), load_embed()
    request(client, RULES, "x", max_tokens=1)  # load the model before the clock starts
    durations = [(3, []), (len(sections), [])]  # fresh measurements per number of chunks
    for question in TIME_QUESTIONS:
        for k, times in durations:
            prompt = build_prompt(question, search(question, sections, embed, k=k))
            start = time.perf_counter()
            usage = request(client, RULES, prompt, max_tokens=1).usage
            seconds = time.perf_counter() - start
            details = getattr(usage, "prompt_tokens_details", None)
            new = usage.prompt_tokens - (getattr(details, "cached_tokens", 0) or 0)
            print(f"{question:<41}{k:>3} chunks {number(usage.prompt_tokens):>6} tokens, "
                  f"new {number(new):>5} {seconds:5.2f} s")
            if new > usage.prompt_tokens / 2:
                times.append(seconds)
    if all(times for _, times in durations):
        print("Mean: " + ", ".join(f"{k} chunks {statistics.mean(t):.2f} s"
                                   for k, t in durations))
    else:
        print("Most of it came from the cache. For fresh numbers with Ollama, first run: "
              f"ollama stop {os.environ['LLM_MODEL']}")


def too_long(client):
    """All chunks and a question that asks for a long answer."""
    notes()
    tok, sections = load_tokenizer(), handbook_sections()
    hits = search(LONG_QUESTION, sections, load_embed(), k=len(sections))
    prompt = build_prompt(LONG_QUESTION, hits)
    overhead = measure_overhead(client, tok, DETAILED)
    size = window()
    read = prompt_tokens(tok, DETAILED, prompt, overhead)
    free = size - read
    print(f"Prompt {number(read)} tokens with {len(hits)} chunks. "
          f"Up to {number(size)}, {number(free)} remain for the answer.\n")
    text, written, full, _ = stream_answer(client, DETAILED, prompt, free)
    if not full:
        print(f"The window did not fill up: {number(read + written)} "
              f"of {number(size)} tokens.")
    else:
        print(f"Prompt {number(read)} + answer so far {number(written)} = "
              f"{number(read + written)} tokens, more than {number(size)}.")
        print("No error message so far; the script stopped, not the server.")
        gone = pushed_out(tok, DETAILED, LONG_QUESTION, hits, size)
        which = f"the rules and sources [1] to [{gone[-1]}]" if gone else "the rules"
        print("Calculated from the log of Ollama 0.40, this pushed out of the window:")
        print(f"{which}.")
    look_up(text, "break")


def with_budget(client):
    """The same question with a budget: room for the answer, the rest for the best."""
    notes()
    tok, sections = load_tokenizer(), handbook_sections()
    hits = search(LONG_QUESTION, sections, load_embed(), k=len(sections))
    overhead = measure_overhead(client, tok, DETAILED)
    size = window()
    limit = size - RESERVE
    chosen, left_out = fill(tok, DETAILED, LONG_QUESTION, hits, limit, overhead)
    prompt = build_prompt(LONG_QUESTION, chosen)
    read = prompt_tokens(tok, DETAILED, prompt, overhead)
    print(f"Budget {number(size)} - {number(RESERVE)} reserve = {number(limit)}: "
          f"{len(chosen)} of {len(hits)} chunks, prompt {number(read)} tokens")
    print(textwrap.fill("left out: " + (", ".join(s.title for _, s in left_out) or "none"),
                        WIDTH, subsequent_indent="  ") + "\n")
    text, written, _, end = stream_answer(client, DETAILED, prompt, size - read,
                                          max_tokens=RESERVE)
    print(f"Prompt {number(read)} + answer {number(written)} = {number(read + written)} "
          f"of {number(size)} tokens. End: {end}")
    look_up(text, "break")


COMMANDS = {"count": count, "chunks": chunks, "time": timing, "too-long": too_long,
            "budget": with_budget}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit('Usage: uv run budget.py count "Your question"\n'
                 "       (or chunks, time, too-long, budget)")
    client = connect()
    if sys.argv[1] == "count":
        count(client, sys.argv[2] if len(sys.argv) > 2 else EXAMPLE)
    else:
        COMMANDS[sys.argv[1]](client)


if __name__ == "__main__":
    main()
