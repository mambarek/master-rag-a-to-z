# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "sentence-transformers==6.3.0"]
# ///
"""Similarity search: which paragraphs in the handbook match the question?"""
import sys
from pathlib import Path

import numpy as np


def search(question, passages, embed, k=3):
    """Returns the k most similar paragraphs as (similarity, text)."""
    vectors = embed(passages)
    query = embed([question])[0]
    scores = vectors @ query  # normalized vectors: dot product = cosine
    best = np.argsort(scores)[::-1][:k]
    return [(float(scores[i]), passages[i]) for i in best]


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: uv run search.py "Your question"')
    from sentence_transformers import SentenceTransformer

    handbook = Path(__file__).with_name("handbook.md").read_text(encoding="utf-8")
    blocks = [b for b in handbook.split("\n\n") if not b.startswith("#")]
    paragraphs = [" ".join(b.split()) for b in blocks]
    model = SentenceTransformer("BAAI/bge-m3")

    def embed(texts):
        return model.encode(texts, normalize_embeddings=True)

    for score, text in search(sys.argv[1], paragraphs, embed):
        print(f"{score:.3f}  {text[:60]}…")


if __name__ == "__main__":
    main()
