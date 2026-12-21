"""English word forms: endings and irregular forms, only with words from the handbook.

Usage: uv run python forms.py show    (examples, how many words get a base form)
       uv run python forms.py index   (new sparse vector bm25_forms, after index.py)
"""
import re
import sys

from qdrant_client import models

from bm25 import words
from data import embedding_text
from document import load_chunks
from index import COLLECTION, bm25_document, connect

ENDINGS = ("ing", "ed", "es", "s")  # the most frequent endings, the longest first
SHORTEST = 3  # the base keeps at least three letters: "red" does not become "r"
IRREGULAR = {  # forms that no ending rule finds: a short list by hand
    "lost": "lose", "left": "leave", "got": "get", "gone": "go", "went": "go", "done": "do",
    "paid": "pay", "bought": "buy", "sent": "send", "took": "take", "taken": "take",
    "made": "make",
}
EXAMPLES = ["booked", "receipts", "lost", "evening", "training"]


def vocabulary(texts):
    """All words of the handbook as our BM25 sees them: lower case, without stop words."""
    return {w for t in texts for w in words(t)}


def base(word, vocabulary):
    """The base form, if the handbook has it: booked -> book; otherwise the word itself."""
    if word in IRREGULAR:
        return IRREGULAR[word]
    for ending in ENDINGS:
        stem = word[:-len(ending)]
        if word.endswith(ending) and len(stem) >= SHORTEST:
            if stem in vocabulary:
                return stem
            if ending in ("ing", "ed") and stem + "e" in vocabulary:  # closing -> close
                return stem + "e"
    return word


def with_forms(text, vocabulary):
    """Text with the base forms added: "booked a desk" becomes "booked book a desk"."""
    result = []
    for word in re.findall(r"\w+(?:-\w+)*", text.lower()):
        result.append(word)
        form = base(word, vocabulary)
        if form != word:
            result.append(form)
    return " ".join(result)


def index(client, texts, collection=COLLECTION):
    """New sparse vector bm25_forms in the collection, from text with base forms."""
    existing = client.get_collection(collection).config.params.sparse_vectors or {}
    if "bm25_forms" in existing:
        client.delete_vector_name(collection, "bm25_forms")
    kind = models.SparseVectorNameConfig(
        sparse=models.SparseVectorConfig(modifier=models.Modifier.IDF))  # like bm25
    client.create_vector_name(collection, vector_name="bm25_forms", vector_name_config=kind)
    v = vocabulary(texts)
    new = [models.PointVectors(id=i, vector={"bm25_forms": bm25_document(with_forms(t, v))})
           for i, t in enumerate(texts)]
    client.update_vectors(collection, points=new, wait=True)


def show(texts):
    v = vocabulary(texts)
    changed = [w for w in v if base(w, v) != w]
    print(f"Vocabulary: {len(v)} words, {len(changed)} of them get a base form")
    for word in EXAMPLES:
        form = base(word, v)
        print(f"{word:<12} -> {form if form != word else 'stays as it is'}")


def main():
    texts = [embedding_text(c) for c in load_chunks()]
    if sys.argv[1:] == ["index"]:
        index(connect(), texts)
        print("bm25_forms created:", len(texts), "chunks")
    else:
        show(texts)


if __name__ == "__main__":
    main()
