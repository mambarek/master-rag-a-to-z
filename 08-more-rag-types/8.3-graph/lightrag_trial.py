# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["lightrag-hku==1.5.8", "ollama==0.6.5"]
# ///
"""New in 8.3: LightRAG as the tool from practice, with qwen3:8b and bge-m3 via Ollama.

Its own environment: the header lines above name the packages (inline metadata, PEP 723).
uv builds an environment from them on the first call, next to the one of the course;
through a dependency, LightRAG needs an older version of a package that the course has in a
newer one.

  ollama pull bge-m3                   # embeddings via Ollama, once
  uv run python measure.py corpus      # corpus and questions as JSON (course environment)
  uv run lightrag_trial.py insert      # the long step: LightRAG builds its own graph
  uv run lightrag_trial.py ask "What does Northwind not pay for?" --mode mix
  uv run lightrag_trial.py contexts    # measurement: only the context per mode
  uv run lightrag_trial.py own         # measurement: answers from LightRAG itself
"""
import argparse
import asyncio
import collections
import json
import time
from pathlib import Path

FOLDER = Path(__file__).parent
DATA = FOLDER / "lightrag-data"
CORPUS = FOLDER / "measurements/corpus.json"
OUTPUT = FOLDER / "measurements/lightrag"
MODES = ("naive", "local", "global", "hybrid", "mix")
MODEL = "qwen3:8b"
# The LightRAG documentation asks for a 32k context; num_predict limits every answer.
OPTIONS = {"num_ctx": 32768, "temperature": 0, "think": False, "num_predict": 3000}
# For the measurement: so little context that it fits into 4,096 tokens together with our
# prompt and 1,000 tokens of answer. Checked by the measurement: the largest prompt of our
# answer calls (tokens_in in measurements/lightrag/answers.jsonl) stays at most 3,096.
LIMITS = {"top_k": 20, "chunk_top_k": 3, "max_entity_tokens": 600,
          "max_relation_tokens": 600, "max_total_tokens": 3500}
CALLS = collections.Counter()
# LightRAG returns this text instead of a context when it has found nothing.
NO_CONTEXT = "[no-context]"


def read_corpus(path=CORPUS):
    if not Path(path).exists():
        raise SystemExit("Write the corpus first: uv run python measure.py corpus")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def documents(texts):
    """One document per file, sections with their heading; LightRAG splits them itself."""
    per_file = collections.defaultdict(list)
    for section_id, text in texts.items():
        file, title = section_id.split("#", 1)
        per_file[file].append(f"## {title}\n\n{text}")
    return ["\n\n".join(parts) for parts in per_file.values()], list(per_file)


def query(mode, context_only):
    """Settings of a query. For the measurement only the context, limited; otherwise the
    defaults of LightRAG. Without a reranker (none is set up)."""
    settings = {"mode": mode, "only_need_context": context_only, "enable_rerank": False}
    return {**settings, **LIMITS} if context_only else settings


def without_context(text):
    """Empty, or the refusal of LightRAG: then the search delivered nothing."""
    return not text.strip() or NO_CONTEXT in text


def check_status(status, expected):
    """LightRAG reports success even when documents fail; so count for yourself."""
    if status.get("failed", 0):
        raise SystemExit(f"{status['failed']} documents failed: {status}")
    if status.get("processed", 0) != expected:
        raise SystemExit(f"only {status.get('processed', 0)} of {expected} documents "
                         f"processed: {status}")
    return status


async def model(prompt, **kwargs):
    """Counts the calls; what LightRAG has in its cache does not call the model again."""
    from lightrag.llm.ollama import ollama_model_complete

    CALLS["model"] += 1
    return await ollama_model_complete(prompt, **kwargs)


def settings():
    """Everything for LightRAG except the two functions (they only exist with LightRAG)."""
    return {
        "working_dir": str(DATA.relative_to(Path.cwd(), walk_up=True)),  # for the log
        "llm_model_name": MODEL,
        "llm_model_kwargs": {"host": "http://localhost:11434", "options": OPTIONS},
        "addon_params": {"language": "English"},
        # Ollama computes one request after the other. With the defaults (four at the same
        # time, 240 s) waiting calls ran into the time limit, and files were missing.
        "llm_model_max_async": 1,
        "default_llm_timeout": 900,
        # Queries not from the cache: otherwise a second query would get the keywords of
        # the first one for free and look cheaper. The extraction stays in the cache.
        "enable_llm_cache": False,
        "enable_llm_cache_for_entity_extract": True,
    }


async def open_rag():
    from lightrag import LightRAG  # only here: it exists only in its own environment
    from lightrag.llm.ollama import ollama_embed

    rag = LightRAG(llm_model_func=model, embedding_func=ollama_embed,  # takes bge-m3
                   **settings())
    await rag.initialize_storages()
    return rag


def write_header(entries):
    path = OUTPUT / "header.json"
    header = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    header.update(entries)
    path.write_text(json.dumps(header, ensure_ascii=False, indent=1), encoding="utf-8")


async def insert():
    import networkx as nx  # comes with LightRAG

    if DATA.exists() and any(DATA.iterdir()):
        raise SystemExit(f"{DATA.name} already exists. For a new build delete the folder.")
    corpus = read_corpus()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rag = await open_rag()
    texts, names = documents(corpus["texts"])
    start = time.time()
    await rag.ainsert(texts, file_paths=names)
    seconds = round(time.time() - start)
    status = await rag.get_processing_status()
    await rag.finalize_storages()
    knowledge_graph = nx.read_graphml(DATA / "graph_chunk_entity_relation.graphml")
    nodes, edges = knowledge_graph.number_of_nodes(), knowledge_graph.number_of_edges()
    print(f"{len(names)} files in {seconds} s, {CALLS['model']} calls; "
          f"{nodes} nodes, {edges} edges")
    write_header({"md5": corpus["md5"], "model": MODEL, "options": OPTIONS,
                  "insert": {"seconds": seconds, "calls": CALLS["model"],
                             "status": status, "nodes": nodes, "edges": edges}})
    check_status(status, len(names))  # only after the header: the error is there as well


async def ask(text, mode, context_only):
    from lightrag import QueryParam

    rag = await open_rag()
    start = time.time()
    answer = await rag.aquery(text, param=QueryParam(**query(mode, context_only)))
    print(answer)
    print(f"\n{time.time() - start:.0f} s, {CALLS['model']} calls of the model")
    await rag.finalize_storages()


async def measurement(context_only):
    """All questions: only contexts (all modes) or answers from LightRAG itself (mix)."""
    from lightrag import QueryParam

    corpus = read_corpus()
    rag = await open_rag()
    modes = MODES if context_only else ("mix",)
    target = OUTPUT / ("contexts.jsonl" if context_only else "own.jsonl")
    with open(target, "w", encoding="utf-8") as out:
        for q in corpus["questions"]:
            for mode in modes:
                before, start, error = CALLS["model"], time.time(), None
                try:
                    text = await rag.aquery(q["question"],
                                            param=QueryParam(**query(mode, context_only)))
                except Exception as e:  # a failure is counted, the measurement goes on
                    text, error = "", type(e).__name__
                line = {"id": q["id"], "mode": mode,
                        "seconds": round(time.time() - start, 2),
                        "calls": CALLS["model"] - before}
                if not error and without_context(text):  # nothing found, no error
                    line["no_context"] = True
                    text = "" if context_only else text
                if context_only:  # tokens counted as in LightRAG
                    tokens = len(rag.tokenizer.encode(text))
                    line.update(context=text, context_tokens=tokens)
                else:
                    line["answer"] = text
                if error:
                    line["error"] = error
                out.write(json.dumps(line, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{q['id']} {mode:7} {line['seconds']:6.1f} s", flush=True)
    await rag.finalize_storages()
    write_header({"contexts" if context_only else "own": {
        "limits": LIMITS if context_only else "defaults",
        "end": time.strftime("%Y-%m-%d %H:%M")}, "end": time.strftime("%Y-%m-%d %H:%M")})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("insert")
    p = commands.add_parser("ask")
    p.add_argument("text")
    p.add_argument("--mode", choices=MODES, default="mix")
    p.add_argument("--context-only", action="store_true")
    commands.add_parser("contexts")
    commands.add_parser("own")
    a = parser.parse_args()
    if a.command == "insert":
        asyncio.run(insert())
    elif a.command == "ask":
        asyncio.run(ask(a.text, a.mode, a.context_only))
    else:
        asyncio.run(measurement(context_only=a.command == "contexts"))


if __name__ == "__main__":
    main()
