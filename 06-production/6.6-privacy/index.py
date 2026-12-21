"""New in 6.2: comparing instead of rebuilding. Only what has changed goes into Qdrant anew."""
import json
import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from document import fingerprint, load_chunks

COLLECTION = "handbook"


def connect():
    load_dotenv()
    return QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


def embedding_text(chunk):
    """The provenance line stands above the text, if there is one."""
    if chunk.provenance:
        return f"{chunk.provenance}\n{chunk.text}"
    return chunk.text


def payload(chunk):
    """The payload: what Qdrant stores with every point, as in 5.3."""
    return {
        "source": chunk.source,
        "title": chunk.sections[0],  # as in 4.1, so older scripts keep working
        "provenance": chunk.provenance,
        "text": chunk.text,
        "sections": chunk.sections,
        "access": chunk.access,  # Qdrant filters by it, since 5.2
    }


def point_id(chunk):
    """The ID of a chunk: the fingerprint of everything Qdrant stores."""
    return fingerprint(json.dumps(payload(chunk), ensure_ascii=False, sort_keys=True))


def existing(client, collection):
    """All IDs that are already in Qdrant, without vectors and payload."""
    ids, offset = set(), None
    while True:
        points, offset = client.scroll(collection, limit=256, offset=offset,
                                       with_payload=False, with_vectors=False)
        ids |= {p.id for p in points}
        if offset is None:
            return ids


def compare(client, chunks, collection=COLLECTION):
    """What is new, what is gone? The IDs are enough for that, no model needed."""
    local = {point_id(c): c for c in chunks}
    present = set()
    if client.collection_exists(collection):
        present = existing(client, collection)
    new = [local[k] for k in sorted(set(local) - present)]
    gone = sorted(present - set(local), key=str)
    return new, gone


def add(client, model, chunks, collection=COLLECTION):
    """Embed and upload; the collection is created the very first time."""
    texts = [embedding_text(c) for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True)
    if not client.collection_exists(collection):
        client.create_collection(
            collection,
            vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        )
    points = [PointStruct(id=point_id(c), vector=v.tolist(), payload=payload(c))
              for c, v in zip(chunks, vectors)]
    client.upsert(collection, points=points)


def main():
    client = connect()
    chunks = load_chunks()
    new, gone = compare(client, chunks)
    if new:  # we load the model only if there is something to embed
        from sentence_transformers import SentenceTransformer

        add(client, SentenceTransformer("BAAI/bge-m3"), new)
    if gone:  # first add, then delete: the collection is never empty
        client.delete(COLLECTION, points_selector=gone)
    print(f"{len(new)} new, {len(gone)} deleted, {len(chunks) - len(new)} unchanged")
    blocked = sum(c.access == "quarantine" for c in chunks)
    print(f"{client.count(COLLECTION).count} points in the collection '{COLLECTION}', "
          f"{blocked} of them in quarantine")


if __name__ == "__main__":
    main()
