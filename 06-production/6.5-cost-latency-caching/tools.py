"""New in 6.5 (optional, part 8): ready-made caches from LangChain. Needs the extra
frameworks (uv sync --extra frameworks). Every run starts with empty caches.

uv run python tools.py llm          set_llm_cache with InMemoryCache and SQLiteCache
uv run python tools.py embeddings   CacheBackedEmbeddings: embeddings on disk
"""
import argparse
import json
import os
import shutil
import time
import warnings
from pathlib import Path

from dotenv import load_dotenv

from load import HANDBOOK
from measure_cache import shorten

FOLDER = Path(__file__).with_name("tools_cache")  # ignored by git
QUESTION = "How many days of annual leave are usual in the UK? One sentence."
ATTEMPTS = (("first question", QUESTION), ("same question", QUESTION),
            ("double space", QUESTION.replace("? ", "?  ")))


def paragraphs(text):
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def first_sentence(warning):
    """A warning without a path and without a link: only its first sentence."""
    return f"Warning: {str(warning.message).split('. ')[0]}"


def llm_caches(args):
    """The PromptCache ready-made: the key comes from the prompt and all settings."""
    with warnings.catch_warnings(record=True) as reported:
        warnings.simplefilter("always")
        from langchain_community.cache import SQLiteCache
    for warning in reported:
        print(first_sentence(warning))  # the package is being replaced
    # A warning from inside the package, not from our code:
    warnings.filterwarnings("ignore", message="The default value of `allowed_objects`")
    from langchain_core.caches import InMemoryCache
    from langchain_core.globals import set_llm_cache
    from langchain_openai import ChatOpenAI

    load_dotenv()
    FOLDER.mkdir(exist_ok=True)
    database = FOLDER / "llm.db"
    database.unlink(missing_ok=True)
    llm = ChatOpenAI(base_url=os.environ["LLM_BASE_URL"], model=os.environ["LLM_MODEL"],
                     api_key=os.environ.get("LLM_API_KEY", "local"), temperature=0,
                     extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")))
    for name, cache in (("InMemoryCache", InMemoryCache()),
                        ("SQLiteCache", SQLiteCache(database_path=str(database)))):
        set_llm_cache(cache)
        print(f"{name}:")
        for what, question in ATTEMPTS[:3 if name == "InMemoryCache" else 2]:
            start = time.perf_counter()
            llm.invoke(question)
            print(f"  {what:22} {time.perf_counter() - start:>7.3f} s")
    set_llm_cache(None)


def embeddings(args):
    """Embeddings on disk: the same text is only embedded once."""
    from langchain_classic.embeddings import CacheBackedEmbeddings
    from langchain_classic.storage import LocalFileStore
    from langchain_huggingface import HuggingFaceEmbeddings

    store = FOLDER / "embeddings"
    shutil.rmtree(store, ignore_errors=True)
    base = HuggingFaceEmbeddings(model_name="BAAI/bge-m3",
                                 encode_kwargs={"normalize_embeddings": True})
    embedding = CacheBackedEmbeddings.from_bytes_store(
        base, LocalFileStore(str(store)), namespace="bge-m3", key_encoder="sha256")
    texts = paragraphs((HANDBOOK / "leave.md").read_text(encoding="utf-8"))
    for round_ in (1, 2):
        start = time.perf_counter()
        embedding.embed_documents(texts)
        duration = time.perf_counter() - start
        print(f"Round {round_}: {len(texts)} paragraphs in {duration:.3f} s")
    start = time.perf_counter()
    for _ in range(2):
        embedding.embed_query("How many days of annual leave do I get?")
    duration = time.perf_counter() - start
    print(shorten(f"The same question twice: {duration:.3f} s, as it does not store "
                  "questions"))
    print(f"Files in the cache: {len(list(store.iterdir()))}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("llm", "embeddings"))
    args = parser.parse_args()
    {"llm": llm_caches, "embeddings": embeddings}[args.command](args)


if __name__ == "__main__":
    main()
