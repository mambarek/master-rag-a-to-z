# /// script
# requires-python = ">=3.12"
# dependencies = ["openai==3.62.2", "python-dotenv==1.2.4", "tokenizers==0.23.3"]
# ///
"""Five terms on your own model (lesson 1.3).

Usage: uv run 01-setup/terms.py tokens
       (or window, temperature, cutoff, hallucination)
"""
import json
import os
import sys
import textwrap
from pathlib import Path

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI
from tokenizers import Tokenizer

FILE = Path(__file__).parent.parent / "handbook" / "leave.md"
QUESTION = "How many days of annual leave do I get?"
RULE = "Answer with a number only."
SHORT = "Answer in one short sentence."
COPIES = (1, 15)  # leave.md once, then so often that it no longer fits into 4,096 tokens


def connect():
    load_dotenv()  # reads .env if present; variables that are already set keep their value
    return OpenAI(
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ.get("LLM_API_KEY", "local"),
    )


def load_tokenizer():
    """The tokenizer of qwen3; the first time it downloads about 11 MB from Hugging Face."""
    return Tokenizer.from_pretrained("Qwen/Qwen3-8B")


def ask(client, text, system=None, temperature=0.0, **more):
    """One request. Returns the answer and how many tokens the server has read."""
    messages = [{"role": "system", "content": system}] if system else []
    answer = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=messages + [{"role": "user", "content": text}],
        temperature=temperature,
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
        **more,
    )
    read = answer.usage.prompt_tokens if answer.usage else 0
    return (answer.choices[0].message.content or "").strip(), read


def count(client, text):
    """Only count: the server reads the text and writes a single token."""
    _, read = ask(client, text, max_tokens=1)
    return read


def split(tokenizer, text):
    """The tokens as readable pieces, without the space at the start."""
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return [tokenizer.decode([i]).strip() for i in ids]


def number(n):
    return f"{n:,}"


def shorten(text, width=76, lines=2):
    """Long answers on two lines; the character … shows that something is missing."""
    parts = textwrap.wrap(" ".join(text.split()), width)
    if len(parts) <= lines:
        return "\n".join(parts)
    return "\n".join(parts[: lines - 1] + [parts[lines - 1] + " …"])


def show(answer):
    print(textwrap.indent(shorten(answer), "  "))


def tokens(client, tokenizer):
    print("Split with the tokenizer of qwen3:")
    for text in (QUESTION, "Wie viele Urlaubstage habe ich?", "reimbursement"):
        pieces = split(tokenizer, text)
        words = len(text.split())
        print(text)
        print("  " + " | ".join(pieces))
        print(f"  {words} {'word' if words == 1 else 'words'}, {len(pieces)} tokens")
    with_question, without = count(client, QUESTION), count(client, "")
    print(f"The server counts {with_question} with the question, {without} without: "
          f"{with_question - without} tokens")


def window(client, tokenizer):
    content = FILE.read_text(encoding="utf-8")
    print("Rule at the start:", RULE)
    for times in COPIES:
        system = RULE + "\n\n" + "\n\n".join([content] * times)
        text = len(tokenizer.encode(system + QUESTION, add_special_tokens=False).ids)
        label = "once" if times == 1 else f"{times} times"
        try:
            answer, read = ask(client, QUESTION, system=system)
        except BadRequestError as error:
            print(f"leave.md {label}: text {number(text)} tokens")
            print("  The server rejects the prompt:")
            show(str(error))
            continue
        print(f"leave.md {label}: text {number(text)} tokens, processed {number(read)}")
        show(answer)
        if times == COPIES[-1] and read >= text:
            print("  (not cut: your context window is larger than 4,096 tokens.)")


def temperature(client):
    request = "Suggest a name for a knowledge assistant. Only the name."
    for value in (1.0, 0.0):
        print(f"Temperature {value:g}:")
        names = []
        for nr in range(1, 9):
            name, _ = ask(client, request, system=SHORT, temperature=value)
            names.append(name)
            print(f"  {nr}  {shorten(name, lines=1)}")
        print(f"  different: {len(set(names))} of 8")


def cutoff(client):
    for text in ("What is the latest stable Python version?",
                 "When does your training data end?",
                 "What year is it?"):
        answer, _ = ask(client, text, system=SHORT)
        print(text)
        show(answer)


def hallucination(client):
    text = "What does the function os.path.ensure_tree do in Python?"
    print(text)
    print(f'With the rule "{SHORT}":')
    show(ask(client, text, system=SHORT)[0])
    print("Without a system message:")
    show(ask(client, text)[0])


def notes(command, environment):
    """What can look different for you than in the video."""
    model = environment.get("LLM_MODEL", "")
    found = []
    if command in ("tokens", "window") and not model.startswith("qwen3"):
        found.append("Note: the counting uses the tokenizer of qwen3, "
                     "your model counts differently.")
    if model.startswith("qwen3") and "LLM_EXTRA_BODY" not in environment:
        found.append("Note: without LLM_EXTRA_BODY, qwen3 thinks before every answer "
                     "(see README and .env.example).")
    return found


COMMANDS = {
    "tokens": tokens,
    "window": window,
    "temperature": temperature,
    "cutoff": cutoff,
    "hallucination": hallucination,
}


def main(argv):
    if len(argv) != 1 or argv[0] not in COMMANDS:
        print("Usage: uv run 01-setup/terms.py " + " | ".join(COMMANDS), file=sys.stderr)
        sys.exit(2)
    name = argv[0]
    client = connect()
    for note in notes(name, os.environ):
        print(note)
    if name in ("tokens", "window"):
        COMMANDS[name](client, load_tokenizer())
    else:
        COMMANDS[name](client)


if __name__ == "__main__":
    main(sys.argv[1:])
