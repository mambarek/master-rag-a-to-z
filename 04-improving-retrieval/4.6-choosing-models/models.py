"""The candidates: embedding models and rerankers, each under a short name."""

EMBEDDING = {
    "bge-m3": "BAAI/bge-m3",  # our model since 2.2: 1024 numbers
    "qwen3-0.6b": "Qwen/Qwen3-Embedding-0.6B",  # newer, same size, with an instruction
    "qwen3-4b": "Qwen/Qwen3-Embedding-4B",  # large: 8 GB, 2560 numbers
    # two small ones, built the same way, 384 numbers each
    "minilm": "sentence-transformers/paraphrase-MiniLM-L12-v2",
    "e5-small": "intfloat/e5-small-v2",
    "e5-plain": "intfloat/e5-small-v2",  # the same model, without the prefix
}

# e5 wants a prefix before questions and texts; it is not stored in the model, so it is here
PREFIX = {"e5-small": {"query": "query: ", "document": "passage: "}}

RERANKER = {
    "bge": "BAAI/bge-reranker-v2-m3",  # cross-encoder from 4.4
    "qwen3": "Qwen/Qwen3-Reranker-0.6B",  # language model, answers yes or no
}


def load_embedding(name):
    """The model with its prefix; without an entry, what the model brings applies."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING[name], prompts=PREFIX.get(name))


def collection(model):
    """One collection per model; bge-m3 stays in 'handbook' as since 4.1."""
    return "handbook" if model == "bge-m3" else f"handbook-{model}"
