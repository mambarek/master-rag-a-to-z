"""Embeds the chunks and stores them in Qdrant, one collection per model."""
import argparse
import os
import time

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Memory, PointStruct, VectorParams

from document import load_chunks

COLLECTION = "handbook"


def connect():
    load_dotenv()
    return QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


def embedding_text(chunk):
    """The provenance line stands above the text, if there is one."""
    if chunk.provenance:
        return f"{chunk.provenance}\n{chunk.text}"
    return chunk.text


def index_chunks(client, model, chunks, collection=COLLECTION, quantization=None):
    texts = [embedding_text(c) for c in chunks]
    # encode_document: texts, not questions; with a prefix if the model wants one
    vectors = model.encode_document(texts, normalize_embeddings=True)
    if client.collection_exists(collection):
        client.delete_collection(collection)
    # quantized: the full vectors go to disk (COLD), the small ones stay in memory
    memory = Memory.COLD if quantization else None  # None: the default of Qdrant
    client.create_collection(
        collection,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE,
                                    memory=memory),
        quantization_config=quantization,  # None: only the full vectors
    )
    points = [
        PointStruct(
            id=i,
            vector=vector.tolist(),
            payload={
                "source": c.source,
                "title": c.sections[0],  # as in 4.1, so older scripts keep working
                "provenance": c.provenance,
                "text": c.text,
                "sections": c.sections,
            },
        )
        for i, (c, vector) in enumerate(zip(chunks, vectors))
    ]
    client.upsert(collection, points=points)


def main():
    from models import EMBEDDING, collection, load_embedding

    parser = argparse.ArgumentParser(description="Embed the handbook with one model")
    parser.add_argument("--model", default="bge-m3", choices=EMBEDDING)
    s = parser.parse_args()  # before the slow loading, so --help answers at once
    model = load_embedding(s.model)
    client, target = connect(), collection(s.model)
    model.encode_document(["warm up"])  # the first call loads the model, it does not count
    start = time.perf_counter()
    index_chunks(client, model, load_chunks(), target)
    seconds = time.perf_counter() - start
    numbers = client.get_collection(target).config.params.vectors.size
    print(f"{client.count(target).count} points with {numbers} numbers each in '{target}', "
          f"{seconds:.1f} s")


if __name__ == "__main__":
    main()
