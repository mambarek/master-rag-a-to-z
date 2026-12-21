"""Measure an embedding model behind an OpenAI-compatible interface."""
import os
import sys
import time

import numpy as np
from dotenv import load_dotenv

from document import load_chunks
from experiment import log, measure
from hybrid import Search
from index import connect, index_chunks


class ApiModel:
    """Looks like a SentenceTransformer to our code, but asks a server."""

    def __init__(self, client, model, instruction="", batch=64):
        self.client, self.model = client, model
        self.instruction, self.batch = instruction, batch

    def _vectors(self, texts):
        vectors = []
        for i in range(0, len(texts), self.batch):  # not everything in one request
            answer = self.client.embeddings.create(model=self.model,
                                                   input=texts[i:i + self.batch])
            vectors += [d.embedding for d in answer.data]
        v = np.array(vectors)
        return v / np.linalg.norm(v, axis=1, keepdims=True)  # not every server does this

    def encode_document(self, texts, **_):
        return self._vectors(list(texts))

    def encode_query(self, question, **_):
        return self._vectors([self.instruction + question])[0]  # we add the instruction


def settings():
    """Address, model, key and instruction; without values bge-m3 on Ollama."""
    load_dotenv()
    return (os.getenv("EMBED_BASE_URL", "http://localhost:11434/v1"),
            os.getenv("EMBED_MODEL", "bge-m3"),
            os.getenv("EMBED_API_KEY", "ollama"),
            os.getenv("EMBED_INSTRUCTION", ""))


def run_name():
    """Name of the run: given as an argument, otherwise api-<model>."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    return f"api-{settings()[1]}"


def main():
    from openai import OpenAI

    url, name, key, instruction = settings()
    model = ApiModel(OpenAI(base_url=url, api_key=key), name, instruction)
    client, target = connect(), "handbook-api"
    index_chunks(client, model, load_chunks(), target)
    search = Search(client, model, target)
    measure(search, None, 1.0, 0, count=1)  # warm up, does not count
    start = time.perf_counter()
    ranks = measure(search, None, 1.0, 0)  # dense only: the model alone
    ms = (time.perf_counter() - start) * 1000 / len(ranks)
    chosen = {"model": name, "weight": 1.0, "candidates": 0, "reranker": None}
    run = log(run_name(), chosen, ranks, ms)
    print(f"{run['name']}: Hit@1 {run['hit1']:.2f}  MRR {run['mrr']:.2f}  "
          f"{run['ms_per_question']:.0f} ms per question")


if __name__ == "__main__":
    main()
