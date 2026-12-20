"""Lets the assistant answer all test questions; saves the answer and the context."""
import json
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from load import load, whole_sections

HERE = Path(__file__).parent
K = 3
RULES = """You answer questions about the handbook of Northwind Ltd.
Use only the sources. After every statement give the source number, for example [1].
If the answer is not in the sources, say: That is not in the handbook.
Answer in at most two short sentences."""


def ranking(question, chunks, vectors, embed):
    """As in 3.2: section IDs, best first, each only once."""
    scores = vectors @ embed([question])[0]
    result = []
    for i in np.argsort(scores)[::-1]:
        if chunks[i].id not in result:
            result.append(chunks[i].id)
    return result


def context(section_ids, texts):
    """The whole sections, numbered as in the prompt from 2.4."""
    return "\n\n".join(f"[{n}] {s}\n{texts[s]}" for n, s in enumerate(section_ids, 1))


def answer(client, question, sources):
    response = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": RULES},
                  {"role": "user",
                   "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"}],
        temperature=0,
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
    )
    return response.choices[0].message.content.strip()


def main():
    from sentence_transformers import SentenceTransformer

    load_dotenv()
    client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                    api_key=os.environ.get("LLM_API_KEY", "local"))
    model = SentenceTransformer("BAAI/bge-m3")

    def embed(texts):
        return model.encode(texts, normalize_embeddings=True)

    chunks, texts = load(), whole_sections()
    vectors = embed([f"{c.title}: {c.text}" for c in chunks])
    lines = (HERE / "test_set.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]

    with (HERE / "answers.jsonl").open("w", encoding="utf-8") as file:
        for n, q in enumerate(questions, 1):
            start = time.time()
            found = ranking(q["question"], chunks, vectors, embed)[:K]
            sources = context(found, texts)
            reply = answer(client, q["question"], sources)
            entry = q | {"found": found, "context": sources, "answer": reply}
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            seconds = time.time() - start
            print(f"[{n}/{len(questions)}] {seconds:4.1f} s  {q['question'][:60]}",
                  flush=True)


if __name__ == "__main__":
    main()
