"""FAISS: exact, HNSW and IVF on the same vectors, every variant against exact."""
import argparse

import faiss

from data import load_data
from measure import HEADER, exact, ranks, row


def flat(vectors):
    """Exact: every question against every vector.

    IP stands for inner product, the dot product; at length one that is the cosine (2.2).
    """
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def hnsw(vectors, m=32):
    """Approximate: the graph from 4.1, every vector with up to m neighbours."""
    index = faiss.IndexHNSWFlat(vectors.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.add(vectors)
    return index


def ivf(vectors, lists):
    """Approximate: k-means splits the vectors into lists, only the nearest are searched."""
    numbers = vectors.shape[1]
    centres = faiss.IndexFlatIP(numbers)  # finds the nearest centres for a question
    index = faiss.IndexIVFFlat(centres, numbers, lists, faiss.METRIC_INNER_PRODUCT)
    index.train(vectors)  # k-means: the centres of the lists
    index.add(vectors)  # every vector goes into the list of its nearest centre
    return index


def search(index, data):
    """Fetch all chunks in order, so that we surely see the rank of the correct one."""
    # search returns two arrays: the scores and the positions of the chunks
    _, positions = index.search(data.question_vectors, len(data.chunks))
    return ranks(positions, data)


def main(argv=None):
    p = argparse.ArgumentParser(description="FAISS: exact, HNSW and IVF")
    p.add_argument("--lists", type=int, default=4, help="nlist: this many lists")
    p.add_argument("--nprobe", type=int, nargs="+", default=[1, 2, 4],
                   help="search this many of the lists, one run per value")
    args = p.parse_args(argv)
    data = load_data()
    reference = ranks(exact(data), data)  # exact by hand: the yardstick
    print(HEADER)
    print(row("exact (NumPy)", reference))
    print(row("FAISS Flat", search(flat(data.vectors), data), reference))
    print(row("FAISS HNSW", search(hnsw(data.vectors), data), reference))
    index = ivf(data.vectors, args.lists)
    for n in args.nprobe:
        index.nprobe = n
        print(row(f"IVF {n} of {args.lists} lists", search(index, data), reference))


if __name__ == "__main__":
    main()
