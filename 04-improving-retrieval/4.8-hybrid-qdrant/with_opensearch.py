"""Word forms in OpenSearch: the English stemmer, with our list of irregular forms in front.

Optional. First, in the lesson folder: docker compose up -d
Usage: uv run python with_opensearch.py show      (create the index, analyze five words)
       uv run python with_opensearch.py measure   (BM25 without and with the list)
"""
import json
import os
import sys

import httpx
from dotenv import load_dotenv

from data import embedding_text, read_test_set
from document import load_chunks
from forms import EXAMPLES, IRREGULAR
from measure import ABOVE, header, rank, row

INDEX = "handbook"


def connect():
    load_dotenv()
    address = os.getenv("OPENSEARCH_URL", "http://127.0.0.1:9200")
    return httpx.Client(base_url=address, timeout=30)


def settings(irregular=IRREGULAR):
    """Two analyzers for the same field: English, and English with our list in front."""
    filters = {
        # "lost => lost, lose": keep the word and add the base form, as in forms.py
        "irregular": {"type": "synonym",
                      "synonyms": [f"{form} => {form}, {base}"
                                   for form, base in irregular.items()]},
        "stop": {"type": "stop", "stopwords": "_english_"},
        "stem": {"type": "stemmer", "language": "english"},
    }
    chain = ["lowercase", "stop", "stem"]
    with_list = ["lowercase", "irregular", *chain[1:]]  # the list before the stemmer
    analyzers = {"english": {"tokenizer": "standard", "filter": chain},
                 "with_list": {"tokenizer": "standard", "filter": with_list}}
    return {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0,
                     "analysis": {"filter": filters, "analyzer": analyzers}},
        "mappings": {"properties": {"text": {
            "type": "text", "analyzer": "english",  # BM25 is the default in OpenSearch
            "fields": {"with_list": {"type": "text", "analyzer": "with_list"}}}}},
    }


def bulk(texts):
    """Many chunks in one request: per chunk one command line and one data line."""
    lines = []
    for i, text in enumerate(texts):
        lines.append(json.dumps({"index": {"_id": str(i)}}))
        lines.append(json.dumps({"text": text}, ensure_ascii=False))
    return "\n".join(lines) + "\n"


def ranking(hits, count):
    """Numbers of the hits in order; chunks without a hit go to the end."""
    ids = [int(h["_id"]) for h in hits]
    return ids + [i for i in range(count) if i not in ids]


def create(client, texts, index=INDEX):
    client.delete(f"/{index}")  # starts fresh; a missing index is no error
    client.put(f"/{index}", json=settings()).raise_for_status()
    client.post(f"/{index}/_bulk?refresh=true", content=bulk(texts).encode(),
                headers={"Content-Type": "application/x-ndjson"}).raise_for_status()


def analyze(client, word, analyzer, index=INDEX):
    """What an analyzer makes of a word: the tokens that go into the index."""
    answer = client.post(f"/{index}/_analyze", json={"analyzer": analyzer, "text": word})
    return [t["token"] for t in answer.json()["tokens"]]


def search(client, question, field, count, index=INDEX):
    answer = client.post(f"/{index}/_search", json={
        "size": count, "query": {"match": {field: question}}})
    return ranking(answer.json()["hits"]["hits"], count)


def measure(client, chunks, questions, index=INDEX):
    """Rank of the correct chunk per question, without and with the list."""
    ranks = {field: [rank(search(client, q["question"], field, len(chunks), index), chunks,
                          set(q["sources"])) for q in questions]
             for field in ("text", "text.with_list")}
    return [header(ABOVE), row("OpenSearch english", ranks["text"]),
            row("  + irregular forms", ranks["text.with_list"], ranks["text"])]


def main():
    command = (sys.argv[1:] or ["show"])[0]
    client = connect()
    chunks = load_chunks()
    if command == "measure":
        for text in measure(client, chunks, read_test_set()):
            print(text)
        return
    create(client, [embedding_text(c) for c in chunks])
    print(f"Index {INDEX}: {len(chunks)} chunks, list of {len(IRREGULAR)} irregular forms")
    for word in EXAMPLES:
        english = " ".join(analyze(client, word, "english"))
        listed = " ".join(analyze(client, word, "with_list"))
        print(f"{word:<12} -> {english:<10} with the list: {listed}")


if __name__ == "__main__":
    main()
