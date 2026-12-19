# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "sentence-transformers==6.3.0",
#     "openai==3.62.2",
#     "python-dotenv==1.2.4",
# ]
# ///
"""The first knowledge assistant: search, build the prompt, answer, show the sources."""
import json
import os
import sys
import textwrap
from pathlib import Path

import numpy as np

from load import load

RULES = """You answer questions about the handbook of Northwind Ltd.
Use only the sources. After every statement give the source number, for example [1].
If the answer is not in the sources, say: That is not in the handbook.
Answer in at most two short sentences."""


def search(question, sections, embed, k=3):
    vectors = embed([f"{s.title}: {s.text}" for s in sections])
    scores = vectors @ embed([question])[0]
    return [(float(scores[i]), sections[i]) for i in np.argsort(scores)[::-1][:k]]


def build_prompt(question, hits):
    sources = "\n\n".join(
        f"[{n}] {s.source} – {s.title}\n{s.text}" for n, (_, s) in enumerate(hits, 1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def answer(prompt):
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()  # variables from .env (lesson 1.2)
    client = OpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.environ.get("LLM_API_KEY", "local"),
    )
    response = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": RULES},
                  {"role": "user", "content": prompt}],
        temperature=0,
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
    )
    return response.choices[0].message.content.strip()


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: uv run rag.py "Your question"')
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")

    def embed(texts):
        return model.encode(texts, normalize_embeddings=True)

    hits = search(sys.argv[1], load(Path(__file__).with_name("handbook")), embed)
    print(textwrap.fill(answer(build_prompt(sys.argv[1], hits)), 90))
    print("\nSources:")
    for n, (score, s) in enumerate(hits, 1):
        print(f"[{n}] {s.source} – {s.title} ({score:.3f})")


if __name__ == "__main__":
    main()
