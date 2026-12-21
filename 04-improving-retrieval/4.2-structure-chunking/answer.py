"""Answers a question with its sources: uv run python answer.py "question" """
import json
import os
import re
import sys

from dotenv import load_dotenv
from openai import OpenAI

from index import COLLECTION, connect

K = 3
RULES = """You answer questions about the handbook of Northwind Ltd.
Use only the sources. After every statement give the source number, for example [1].
If the answer is not in the sources, say: That is not in the handbook.
Answer in at most two short sentences."""


def main():
    from sentence_transformers import SentenceTransformer

    question = sys.argv[1]
    load_dotenv()
    llm = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                 api_key=os.environ.get("LLM_API_KEY", "local"))
    model = SentenceTransformer("BAAI/bge-m3")

    vector = model.encode(question, normalize_embeddings=True).tolist()
    points = connect().query_points(COLLECTION, query=vector, limit=K).points
    sources = "\n\n".join(
        f"[{n}] {p.payload['provenance']}\n{p.payload['text']}"
        for n, p in enumerate(points, 1)
    )

    response = llm.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": RULES},
                  {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"}],
        temperature=0,
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
    )
    text = response.choices[0].message.content.strip()
    print(text)

    # only the sources the answer really cites
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    if cited:
        print("\nSources:")
    for n in cited:
        if 1 <= n <= len(points):
            p = points[n - 1].payload
            print(f"  [{n}] {p['provenance']}  ({p['source']})")


if __name__ == "__main__":
    main()
