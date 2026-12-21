"""Chroma: a database inside your own Python process, stored in a folder."""
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings

from data import load_data, load_model
from measure import HEADER, exact, ranks, row

FOLDER = Path(__file__).with_name("chroma_data")
NAME = "handbook"
QUESTION = "How long is the notice period?"


def connect():
    # telemetry off: older versions of Chroma send anonymous usage data otherwise
    settings = Settings(anonymized_telemetry=False)
    return chromadb.PersistentClient(path=str(FOLDER), settings=settings)


def fill(client, data):
    if NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(NAME)  # start fresh, otherwise old entries would stay
    collection = client.create_collection(
        NAME,
        embedding_function=None,  # our own vectors; otherwise Chroma embeds by itself
        configuration={"hnsw": {"space": "cosine"}},  # without it Chroma uses l2
    )
    collection.add(
        ids=[str(i) for i in range(len(data.chunks))],  # IDs in Chroma are text
        embeddings=data.vectors,
        documents=[c.text for c in data.chunks],
        metadatas=[{"source": c.source} for c in data.chunks],
    )
    return collection


def measure():
    data = load_data()
    collection = fill(connect(), data)
    print(f"Collection {NAME}: {collection.count()} entries in the folder {FOLDER.name}")
    count = len(data.chunks)
    answer = collection.query(query_embeddings=data.question_vectors, n_results=count)
    lists = [[int(i) for i in ids] for ids in answer["ids"]]  # IDs back to positions
    reference = ranks(exact(data), data)
    print(HEADER)
    print(row("exact (NumPy)", reference))
    print(row("Chroma", ranks(lists, data), reference))
    distance = answer["distances"][0][0]  # question 1, the first chunk
    similarity = float(data.question_vectors[0] @ data.vectors[lists[0][0]])
    print(f"Question 1, first chunk: distance {distance:.4f} = 1 - similarity "
          f"{similarity:.4f}")


def show(answer):
    for distance, meta, text in zip(answer["distances"][0], answer["metadatas"][0],
                                    answer["documents"][0]):
        print(f"  {distance:.3f}  {meta['source']:<14} {text[:52]}")


def filtered(without="hr.md"):
    question = load_model().encode_query(QUESTION, normalize_embeddings=True)
    collection = connect().get_collection(NAME)
    print(QUESTION)
    print("without a filter")
    show(collection.query(query_embeddings=[question], n_results=2))
    print(f"without chunks from {without}")
    show(collection.query(query_embeddings=[question], n_results=2,
                          where={"source": {"$ne": without}}))  # $ne: not equal


def main(argv=None):
    command = sys.argv[1:] if argv is None else argv
    if command[:1] == ["filter"]:
        filtered(*command[1:2])
    elif command in ([], ["measure"]):
        measure()
    else:
        sys.exit("Usage: uv run python with_chroma.py measure | filter [source]")


if __name__ == "__main__":
    main()
