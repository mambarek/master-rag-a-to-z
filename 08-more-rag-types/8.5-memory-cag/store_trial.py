"""New in 8.5: the tool from practice. The LangGraph store as a collection of free
memories, with semantic search and one namespace per user. Only for looking at.

uv run python store_trial.py "Can I come to work by car?"
"""
import argparse

from langgraph.store.memory import InMemoryStore

MEMORIES = {
    "user-1": ["Works in Leeds.", "Cycles to work.", "Has a daughter, she is three years old.",
               "Wants to learn Python."],
    "user-2": ["Works at the head office in Bristol."],
}


def build_store(embed, dims=1024):
    """A store in memory. index: with this function it embeds questions and the field
    "text" of every value. Without fields it would be the whole dictionary as JSON."""
    store = InMemoryStore(index={"embed": embed, "dims": dims, "fields": ["text"]})
    for user, texts in MEMORIES.items():
        for n, text in enumerate(texts, 1):
            # namespace, key, value
            store.put((user, "memories"), f"m{n}", {"text": text})
    return store


def search(store, user, question, count=2):
    """The most similar memories, only in the namespace of this user."""
    hits = store.search((user, "memories"), query=question, limit=count)
    return [(h.value["text"], h.score) for h in hits]


def main():
    from sentence_transformers import SentenceTransformer

    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="Can I come to work by car?")
    args = parser.parse_args()
    model = SentenceTransformer("BAAI/bge-m3")  # as in the search of the handbook

    def embed(texts):
        return model.encode(list(texts), normalize_embeddings=True).tolist()

    store = build_store(embed)
    print(f"Question: {args.question}")
    for text, score in search(store, "user-1", args.question):
        print(f"  {score:.3f}  {text}")
    print(f"Namespaces: {store.list_namespaces()}")
    store.delete(("user-1", "memories"), "m1")
    print(f"After delete: {store.get(('user-1', 'memories'), 'm1')}")
    try:  # expiry in minutes; only works with a store in a database
        store.put(("user-1", "memories"), "m5", {"text": "New."}, ttl=60 * 24 * 365)
    except NotImplementedError as error:
        print(f"ttl: {error}")


if __name__ == "__main__":
    main()
