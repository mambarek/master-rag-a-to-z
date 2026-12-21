"""One collection for the hybrid search: Qdrant stores the vectors and computes BM25.

Usage: uv run python index.py   (creates handbook_hybrid afresh; handbook from 4.1 stays)
"""
import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from data import embedding_text, load_data

COLLECTION = "handbook_hybrid"
AVERAGE_LENGTH = 23.5  # words per chunk on average, counted with our BM25 from 4.3
# the same options when storing and with every question
OPTIONS = {"language": "english", "avg_len": AVERAGE_LENGTH}


def connect():
    load_dotenv()
    return QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


def bm25_document(text, options=OPTIONS):
    """Text instead of numbers: the server computes the sparse vector for BM25."""
    return models.Document(text=text, model="Qdrant/bm25", options=options)


def create(client, data, collection=COLLECTION):
    if client.collection_exists(collection):
        client.delete_collection(collection)
    size = data.vectors.shape[1]  # 1024 with bge-m3
    client.create_collection(
        collection,
        vectors_config={"dense": models.VectorParams(size=size,
                                                     distance=models.Distance.COSINE)},
        sparse_vectors_config={  # IDF: the server counts in how many chunks a word occurs
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
            "bm25_std": models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    )
    points = []
    for i, (chunk, vector) in enumerate(zip(data.chunks, data.vectors)):
        text = embedding_text(chunk)
        vectors = {"dense": vector.tolist(),
                   "bm25": bm25_document(text),            # our settings
                   "bm25_std": bm25_document(text, None)}  # standard values, for comparison
        payload = {"text": text, "source": chunk.source, "provenance": chunk.provenance}
        points.append(models.PointStruct(id=i, vector=vectors, payload=payload))
    client.upsert(collection, points=points, wait=True)
    # second way to BM25: a full-text index on the text
    client.create_payload_index(collection, "text", field_schema=models.TextIndexParams(
        type="text", tokenizer="word", lowercase=True,
        stemmer=models.SnowballParams(type="snowball", language="english"),
        stopwords=models.StopwordsSet(languages=["english"]),
        scoring=models.TextScoringParams(type="bm25"),
    ), wait=True)


def main():
    data = load_data()
    client = connect()
    create(client, data)
    info = client.get_collection(COLLECTION)
    vectors = [*info.config.params.vectors, *info.config.params.sparse_vectors]
    print(f"{COLLECTION}: {info.points_count} chunks")
    print("Vectors:", ", ".join(vectors))
    print("Full-text index on:", ", ".join(info.payload_schema))


if __name__ == "__main__":
    main()
