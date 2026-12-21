"""Save memory: fewer numbers (Matryoshka) and fewer bits per number (quantization)."""
import sys

import numpy as np

from compare import verdict
from document import load_chunks
from experiment import rank_of, read_test_set
from hybrid import ranking
from index import connect, embedding_text, index_chunks
from models import load_embedding

NUMBERS = [1024, 512, 256, 128, 64]


def shorten(vectors, numbers):
    """Matryoshka: keep the first numbers and bring the length back to one."""
    part = vectors[:, :numbers]
    return part / np.linalg.norm(part, axis=1, keepdims=True)


def as_int8(vectors, chunks):
    """Every number on 256 levels; the span per position comes from the chunk vectors."""
    low, high = chunks.min(axis=0), chunks.max(axis=0)
    step = (high - low) / 255
    return np.clip(np.round((vectors - low) / step) - 128, -128, 127).astype(np.int8)


def as_bits(vectors):
    """One bit per number: 1 if it is greater than zero; eight bits go into one byte."""
    return np.packbits(vectors > 0, axis=1)


def hamming(bits, question):
    """Number of bits in which each chunk differs from the question."""
    return np.unpackbits(bits ^ question, axis=1).sum(axis=1)


def metrics(ranks):
    """Hit@1 and MRR; a rank None (not found) counts as zero."""
    hit1 = sum(r == 1 for r in ranks) / len(ranks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    return hit1, mrr


def ranks_of(scores, chunks, questions):
    """Scores per question and chunk (higher = more alike) -> rank of the right section."""
    pairs = zip(scores, questions)
    return [rank_of(ranking(s), chunks, set(q["sources"])) for s, q in pairs]


def vectors(name, chunks, questions):
    model = load_embedding(name)
    texts = [embedding_text(c) for c in chunks]
    c = model.encode_document(texts, normalize_embeddings=True)
    q = model.encode_query([x["question"] for x in questions], normalize_embeddings=True)
    return model, c, q


def column(new, old=None):
    """Hit@1, plus the verdict against old (as in compare.py); without old only Hit@1."""
    hit1 = metrics(new)[0]
    if old is None:
        return f"{hit1:.2f}"
    return f"{hit1:.2f} {verdict(old, new)[2]}"


def matryoshka(chunks, questions):
    vecs, results = {}, {}  # per model: the vectors, and per length the ranks
    for name in ("bge-m3", "qwen3-0.6b"):
        _, c, q = vectors(name, chunks, questions)
        vecs[name] = c, q
        results[name] = {n: ranks_of(shorten(q, n) @ shorten(c, n).T, chunks, questions)
                         for n in NUMBERS}
    print(f"{'Numbers':>7}{'Bytes':>6}  {'bge-m3':<24}qwen3-0.6b   (Hit@1, against 1024)")
    for n in NUMBERS:
        # every length against the full one; the row 1024 is itself the reference
        columns = [column(results[m][n], results[m][1024] if n < 1024 else None)
                   for m in results]
        print(f"{n:>7}{n * 4:>6}  {columns[0]:<24}{columns[1]}")
    c, q = vecs["qwen3-0.6b"]
    raw = ranks_of(q[:, :256] @ c[:, :256].T, chunks, questions)  # length now below 1
    print(f"qwen3-0.6b, 256 numbers, not normalized again: "
          f"{column(raw, results['qwen3-0.6b'][256])}")


def quantize(chunks, questions):
    _, c, q = vectors("bge-m3", chunks, questions)
    c8, q8 = as_int8(c, c), as_int8(q, c)  # span only from the chunks
    cb, qb = as_bits(c), as_bits(q)
    forms = [
        ("float32", c.nbytes // len(c), q @ c.T),
        ("int8", c8.nbytes // len(c), q8.astype(np.int32) @ c8.astype(np.int32).T),
        # whole numbers: ties happen often, then the sort order decides
        ("binary (Hamming distance)", cb.nbytes // len(c), [-hamming(cb, x) for x in qb]),
    ]
    print(f"{'bge-m3, 1024 numbers':<27}{'Bytes':>5}  Hit@1, against float32")
    full = ranks_of(forms[0][2], chunks, questions)  # float32 is the reference
    for name, size, scores in forms:
        new = ranks_of(scores, chunks, questions)
        print(f"{name:<27}{size:>5}  {column(new, None if name == 'float32' else full)}")


def qdrant(chunks, questions):
    from qdrant_client.models import (BinaryQuantization, BinaryQuantizationConfig, Memory,
                                      QuantizationSearchParams, SearchParams)

    model, _, q = vectors("bge-m3", chunks, questions)
    client, target = connect(), "handbook-binary"
    binary = BinaryQuantization(  # PINNED: the small vectors stay in memory for good
        binary=BinaryQuantizationConfig(memory=Memory.PINNED))
    index_chunks(client, model, chunks, target, binary)  # the full ones go to disk
    print(f"Collection '{target}': {client.count(target).count} points, binary quantized")
    kinds = {
        "full vectors": QuantizationSearchParams(ignore=True),
        "binary without rescoring": QuantizationSearchParams(rescore=False),
        # rescoring: twice as many candidates from binary, then reordered with the full ones
        "binary with rescoring": QuantizationSearchParams(rescore=True, oversampling=2.0),
    }
    full = None
    for kind, quantization in kinds.items():
        params = SearchParams(quantization=quantization)
        found = []
        for question, vector in zip(questions, q):
            points = client.query_points(target, query=vector.tolist(), limit=10,
                                         search_params=params).points
            found.append(rank_of([p.id for p in points], chunks, set(question["sources"])))
        print(f"{kind:<26}{column(found, full)}")
        full = full or found
    client.delete_collection(target)  # only for trying it out
    print(f"Collection '{target}' deleted again")


def main():
    commands = {"matryoshka": matryoshka, "quantize": quantize, "qdrant": qdrant}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit("Usage: uv run python shrink.py matryoshka | quantize | qdrant")
    commands[sys.argv[1]](load_chunks(), read_test_set())


if __name__ == "__main__":
    main()
