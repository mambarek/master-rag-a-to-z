"""Embeds all sections of the handbook and stores them in Qdrant."""
import os
import time

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from load import load

COLLECTION = "handbook"


def connect():
    load_dotenv()
    return QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


def main():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")
    chunks = load()

    start = time.time()
    texts = [f"{c.title}: {c.text}" for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True)
    print(f"{len(chunks)} chunks embedded in {time.time() - start:.1f} s")

    client = connect()
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=i,
            vector=vector.tolist(),
            payload={"source": c.source, "title": c.title, "text": c.text},
        )
        for i, (c, vector) in enumerate(zip(chunks, vectors))
    ]
    client.upsert(COLLECTION, points=points)
    print(f"{client.count(COLLECTION).count} points in the collection '{COLLECTION}'")


if __name__ == "__main__":
    main()
