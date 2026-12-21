"""Speed with many vectors: exact, HNSW and IVF, Recall@10 against the exact search.

The vectors are generated automatically. Real embeddings carry their meaning in a few
directions, similar texts lie close together. Purely random vectors would not have that.
So we mix 16 random base directions and add a little noise.
"""
import argparse
import time

import faiss
import numpy as np

NUMBERS, K = 1024, 10  # as many numbers as bge-m3; recall over the ten nearest


def directions(rng, count=16):
    return rng.standard_normal((count, NUMBERS), dtype=np.float32)


def generate(count, rng, base):
    """Per vector: a random mix of the base directions, plus noise."""
    mix = rng.standard_normal((count, len(base)), dtype=np.float32)
    noise = rng.standard_normal((count, NUMBERS), dtype=np.float32)
    vectors = mix @ base + 0.5 * noise
    faiss.normalize_L2(vectors)  # to length one, right inside the array
    return vectors


def recall(found, true):
    """Share of the true ten nearest neighbours that the search found as well."""
    return np.mean([len(set(f) & set(t)) / K for f, t in zip(found, true)])


def ms_per_question(index, questions):
    """Like an assistant: one question after the other, the time averaged."""
    start = time.perf_counter()
    for question in questions:
        index.search(question[None, :], K)  # [None, :] turns the vector into a row
    return (time.perf_counter() - start) * 1000 / len(questions)


def show(name, value, ms):
    print(f"{name:<20}Recall@10 {value:6.1%}  {ms:6.2f} ms per question")


def main(argv=None):
    p = argparse.ArgumentParser(description="Speed with many vectors")
    p.add_argument("kind", choices=["hnsw", "ivf"])
    p.add_argument("--count", type=int, default=100_000)
    p.add_argument("--values", type=int, nargs="+",
                   help="efSearch for hnsw, nprobe for ivf")
    args = p.parse_args(argv)

    rng = np.random.default_rng(47)  # fixed seed: the same vectors every time
    base = directions(rng)
    vectors, questions = generate(args.count, rng, base), generate(1000, rng, base)
    print(f"{args.count:,} vectors, generated automatically, {vectors.nbytes / 1e6:.0f} MB")
    exact = faiss.IndexFlatIP(NUMBERS)
    exact.add(vectors)
    _, true = exact.search(questions, K)  # the true ten nearest per question
    show("exact", 1.0, ms_per_question(exact, questions[:200]))

    start = time.perf_counter()
    if args.kind == "hnsw":
        index = faiss.IndexHNSWFlat(NUMBERS, 32, faiss.METRIC_INNER_PRODUCT)  # M = 32
        index.hnsw.efConstruction = 64  # 64 candidates per step while building
        index.add(vectors)
        seconds = time.perf_counter() - start
        print(f"HNSW built in {seconds:.1f} s (M 32, efConstruction 64)")
    else:
        lists = int(4 * np.sqrt(args.count))  # rule of thumb: 4 times the square root
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(NUMBERS), NUMBERS, lists,
                                   faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
        index.add(vectors)
        seconds = time.perf_counter() - start
        print(f"IVF trained and filled in {seconds:.1f} s ({lists} lists)")

    for value in args.values or ([16, 32, 64, 128, 256] if args.kind == "hnsw"
                                 else [1, 4, 16, 64, 256]):
        if args.kind == "hnsw":
            index.hnsw.efSearch, name = value, f"HNSW efSearch {value}"
        else:
            index.nprobe, name = value, f"IVF nprobe {value}"
        _, found = index.search(questions, K)
        show(name, recall(found, true), ms_per_question(index, questions[:200]))


if __name__ == "__main__":
    main()
