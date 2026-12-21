"""As in 5.2, new in 5.3: chunks from the quarantine get the access quarantine."""
import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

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


def index_chunks(client, model, chunks, collection=COLLECTION):
    texts = [embedding_text(c) for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True)
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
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
                "access": c.access,  # new in 5.2: Qdrant filters by it
            },
        )
        for i, (c, vector) in enumerate(zip(chunks, vectors))
    ]
    client.upsert(collection, points=points)


def main():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("BAAI/bge-m3")
    client = connect()
    chunks = load_chunks()
    index_chunks(client, model, chunks)
    blocked = sum(c.access == "quarantine" for c in chunks)
    print(f"{client.count(COLLECTION).count} points in the collection '{COLLECTION}', "
          f"{blocked} of them in quarantine")


if __name__ == "__main__":
    main()
