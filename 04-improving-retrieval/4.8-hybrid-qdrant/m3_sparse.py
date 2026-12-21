"""Learned weights for words: bge-m3 sparse, without an extra package.

Besides the dense vector, bge-m3 has a small layer that gives every token a weight.
Its weights are in sparse_linear.pt in the official model repository (3.5 KB, loaded once).

Usage: uv run python m3_sparse.py show
       uv run python m3_sparse.py index        (new sparse vector m3, after index.py)
       uv run python m3_sparse.py search "text"
"""
import sys

import torch
from huggingface_hub import hf_hub_download
from qdrant_client import models

from data import MODEL, embedding_text, load_model
from document import load_chunks
from index import COLLECTION, connect
from search import lines

# the state of the model repository we measured with
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
EXAMPLE = "How big is the learning budget?"


def load_linear():
    """The layer 1024 -> 1 with its weights from sparse_linear.pt."""
    try:
        path = hf_hub_download(MODEL, "sparse_linear.pt", revision=REVISION)
    except Exception as error:  # without a network and without the file in the cache
        raise SystemExit("sparse_linear.pt is missing from the model cache. Load it once "
                         "with a network, see README (lesson 4.8).") from error
    linear = torch.nn.Linear(1024, 1)
    # weights_only: load only numbers, no Python code from the file
    linear.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return linear


def sparse_from(ids, weights, special):
    """The largest weight per token number; special tokens and zeros drop out."""
    result = {}
    for i, w in zip(ids, weights):
        if i not in special and w > 0:
            result[i] = max(result.get(i, 0.0), w)
    return result


def as_vector(weights):
    """For Qdrant: numbers and weights as a sparse vector."""
    return models.SparseVector(indices=list(weights), values=list(weights.values()))


class M3:
    def __init__(self, model=None):
        self.model = model or load_model()
        self.tokenizer = self.model.tokenizer
        self.net = self.model[0].auto_model.eval()  # the network itself, without pooling
        self.linear = load_linear().to(self.net.device)
        self.special = set(self.tokenizer.all_special_ids)

    @torch.no_grad()  # only compute, learn nothing
    def weights(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {name: t.to(self.net.device) for name, t in inputs.items()}
        states = self.net(**inputs).last_hidden_state[0]  # 1024 numbers per token
        w = torch.relu(self.linear(states)).squeeze(-1).cpu()  # one weight per token
        return sparse_from(inputs["input_ids"][0].tolist(), w.tolist(), self.special)

    def tokens(self, weights):
        """The same weights, with the tokens instead of the numbers."""
        return {self.tokenizer.convert_ids_to_tokens(i): w for i, w in weights.items()}


def index(client, m3, texts, collection=COLLECTION):
    """New sparse vector m3, without IDF: the model has learned the weights."""
    existing = client.get_collection(collection).config.params.sparse_vectors or {}
    if "m3" in existing:
        client.delete_vector_name(collection, "m3")
    kind = models.SparseVectorNameConfig(sparse=models.SparseVectorConfig())  # no modifier
    client.create_vector_name(collection, vector_name="m3", vector_name_config=kind)
    new = [models.PointVectors(id=i, vector={"m3": as_vector(m3.weights(t))})
           for i, t in enumerate(texts)]
    client.update_vectors(collection, points=new, wait=True)


def search(client, m3, text, collection=COLLECTION, count=3):
    return client.query_points(collection, query=as_vector(m3.weights(text)), using="m3",
                               limit=count, with_payload=True).points


def main():
    command, *rest = sys.argv[1:] or ["show"]
    m3 = M3()
    if command == "index":
        texts = [embedding_text(c) for c in load_chunks()]
        index(connect(), m3, texts)
        print("m3 created:", len(texts), "chunks")
    elif command == "search":
        print(f"Question: {rest[0]}")
        for line in lines("m3", search(connect(), m3, rest[0])):
            print(line)
    else:
        tokens = m3.tokens(m3.weights(EXAMPLE))
        print(EXAMPLE)
        for token, w in sorted(tokens.items(), key=lambda pair: -pair[1])[:6]:
            print(f"  {token:<16}{w:.2f}")
        for word in ("budget", "Budget"):
            print(f"{word} alone:", " ".join(m3.tokens(m3.weights(word))))


if __name__ == "__main__":
    main()
