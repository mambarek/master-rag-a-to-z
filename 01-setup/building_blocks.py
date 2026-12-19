# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "sentence-transformers==6.3.0", "openai==3.62.2",
#                 "python-dotenv==1.2.4"]
# ///
"""The building blocks of a RAG system: indexing once, a query per question (lesson 1.4).

Usage: uv run 01-setup/building_blocks.py pipelines  (also with your own "questions")
       uv run 01-setup/building_blocks.py models     (first time: --download, about 570 MB)
"""
import json
import os
import re
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent.parent / "handbook"
EXCLUDED = {"purchasing.md"}  # contains a smuggled-in instruction, topic of lesson 5.3
MODEL = "BAAI/bge-m3"
SMALL_MULTI = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SMALL_EN = "sentence-transformers/all-MiniLM-L6-v2"
QUESTIONS = ["How many days of annual leave do I get?", "How do I get a new laptop?"]
RULES = """You answer questions about the handbook of Northwind Ltd.
Use only the sources. After every statement give the source number, for example [1].
If the answer is not in the sources, say: That is not in the handbook.
Answer in at most two short sentences."""
USAGE = ('Usage: uv run 01-setup/building_blocks.py pipelines ["question" ...]'
         ' | models [--download]')


class WrongModel(Exception):
    """The index and the question come from different embedding models."""


def load_model(name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def connect():
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()  # reads .env if present; variables that are already set keep their value
    return OpenAI(base_url=os.environ["LLM_BASE_URL"],
                  api_key=os.environ.get("LLM_API_KEY", "local"))


def short(name):
    return name.split("/")[-1]


def load_chunks(folder):
    """Data source and preparation: one chunk per heading, with file and title."""
    chunks = []
    for file in sorted(Path(folder).glob("*.md")):
        if file.name in EXCLUDED:
            continue
        text = file.read_text(encoding="utf-8")
        for block in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
            title, _, content = block.partition("\n")
            if content.strip():
                chunks.append((file.name, title.strip(), " ".join(content.split())))
    return chunks


def embed(model, texts):
    """Embedding model: turns every text into a list of numbers, a vector."""
    return model.encode(texts, normalize_embeddings=True)


def build_index(model, chunks, name):
    """A vector database in miniature: vectors, texts and details, plus the model."""
    # the heading is embedded too, it often says the most about the chunk
    texts = [f"{title}: {content}" for _, title, content in chunks]
    return {
        "vectors": embed(model, texts),
        "sources": [source for source, _, _ in chunks],
        "titles": [title for _, title, _ in chunks],
        "texts": [content for _, _, content in chunks],
        "model": name,  # the model belongs to the index
    }


def check(index, name):
    """Stops if the question would come from a different model than the index."""
    if index["model"] != name:
        raise WrongModel(f"The index was built with {short(index['model'])}, "
                         f"the question would come from {short(name)}. "
                         "Please rebuild the index with the same model.")


def search(index, question_vector, k=3):
    """Retriever: the k chunks whose vector is most similar to the question's."""
    scores = index["vectors"] @ question_vector
    best = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), index["sources"][i], index["titles"][i], index["texts"][i])
            for i in best]


def build_prompt(question, hits):
    """Prompt augmentation: the chunks found, as numbered sources before the question."""
    sources = "\n\n".join(f"[{n}] {source} – {title}\n{text}"
                          for n, (_, source, title, text) in enumerate(hits, 1))
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def answer(client, prompt):
    """LLM: writes the answer from the rules and the prompt, plus the number of tokens."""
    response = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": RULES},
                  {"role": "user", "content": prompt}],
        temperature=0,
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
    )
    tokens = response.usage.completion_tokens if response.usage else 0
    return (response.choices[0].message.content or "").strip(), tokens


def timed(times, stage, function, *arguments):
    """Calls the function and remembers how long it took."""
    start = time.perf_counter()
    result = function(*arguments)
    times[stage] = time.perf_counter() - start
    return result


def duration(seconds):
    """Below one second in milliseconds."""
    if seconds < 0.001:
        return f"{seconds * 1000:.2f} ms"
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.1f} s"


def score(value):
    """Similarity with three decimal places."""
    return f"{value:.3f}"


def indented(text):
    return textwrap.fill(text, 88, initial_indent="  ", subsequent_indent="  ")


def pipelines(questions, client, load=load_model, folder=FOLDER, name=MODEL):
    """First the indexing pipeline once, then the query pipeline for every question."""
    times = {}
    model = timed(times, "start", load, name)
    start = duration(times["start"])
    print(f"Start (loading packages and model, not part of the pipelines): {start}")

    chunks = timed(times, "load", load_chunks, folder)
    if not chunks:
        sys.exit(f"No chunks found in {folder}")
    index = timed(times, "embed", build_index, model, chunks, name)
    files, numbers = len(set(index["sources"])), index["vectors"].shape[1]
    per_second = round(len(chunks) / times["embed"])
    print(f"\nIndexing, once: {files} files, {len(chunks)} chunks, "
          f"{numbers} numbers each")
    print(f"  loaded and split in {duration(times['load'])}")
    print(f"  embedded in {duration(times['embed'])}, "
          f"about {per_second} chunks per second")
    print(f"  index in memory, built with {short(name)}")

    print("\nQuery, for every question:")
    for n, text in enumerate(questions, 1):
        if n > 1:
            print()  # blank line between the questions
        times = {}
        check(index, name)
        question_vector = timed(times, "embed question", embed, model, [text])[0]
        hits = timed(times, "search", search, index, question_vector)
        prompt = timed(times, "build prompt", build_prompt, text, hits)
        reply, tokens = timed(times, "answer", answer, client, prompt)
        print(f"Question {n}: {text}")
        print(indented(reply))
        for nr, (value, source, title, _) in enumerate(hits, 1):
            print(f"  [{nr}] {source} – {title} ({score(value)})")
        for stage, seconds in times.items():  # names on the left, times right-aligned
            end = f" ({tokens} tokens)" if stage == "answer" else ""
            print(f"  {stage:<16}{duration(seconds):>9}{end}")


def in_cache(name):
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(name, "config.json"), str)


def show(hits):
    for value, source, title, _ in hits:
        print(f"    {score(value)}  {source} – {title}")


def models(load=load_model, folder=FOLDER, download=False, in_cache=in_cache):
    """What happens when chunks and question come from different embedding models."""
    missing = [short(n) for n in (SMALL_MULTI, SMALL_EN) if not in_cache(n)]
    if missing and not download:
        sys.exit("For this the script downloads two small models, together about 570 MB "
                 f"(missing: {', '.join(missing)}).\n"
                 "Start it with: uv run 01-setup/building_blocks.py models --download")
    chunks = load_chunks(folder)
    large, english = load(MODEL), load(SMALL_EN)
    index = build_index(large, chunks, MODEL)
    question_vector = embed(english, [QUESTIONS[0]])[0]
    print(f"Case 1: chunks from {short(MODEL)} ({index['vectors'].shape[1]} numbers), "
          f"question from {short(SMALL_EN)} ({len(question_vector)} numbers)")
    try:
        search(index, question_vector)
    except ValueError as error:
        print("  numpy stops:")
        print(indented(str(error)))

    multilingual = load(SMALL_MULTI)
    index = build_index(multilingual, chunks, SMALL_MULTI)
    numbers = index["vectors"].shape[1]
    print(f"\nCase 2: chunks from {short(SMALL_MULTI)} ({numbers} numbers)")
    print(f"  Question: {QUESTIONS[0]}")
    print("  same model:")
    show(search(index, embed(multilingual, [QUESTIONS[0]])[0]))
    print(f"  different model, {short(SMALL_EN)} ({len(question_vector)} numbers):")
    show(search(index, question_vector))

    print("\nCase 3: with a check before the search")
    try:
        check(index, SMALL_EN)
    except WrongModel as error:
        print(indented(f"Stop: {error}"))


def main(arguments):
    command = arguments[0] if arguments else ""
    if command == "pipelines":
        from openai import APIConnectionError

        try:
            pipelines(arguments[1:] or QUESTIONS, connect())
        except APIConnectionError:
            address = os.environ["LLM_BASE_URL"]
            sys.exit(f"No language model reachable at {address}. "
                     "Is Ollama running? (lesson 1.2)")
    elif command == "models" and arguments[1:] in ([], ["--download"]):
        models(download=arguments[1:] == ["--download"])
    else:
        print(USAGE, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
