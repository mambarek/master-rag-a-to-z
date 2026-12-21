"""Lesson 4.11, optional: rewriting questions with tools from practice.

- MultiQueryRetriever (LangChain, package langchain-classic): several versions.
- HypotheticalDocumentEmbedder (LangChain): HyDE as an embeddings class.
- QueryFusionRetriever (LlamaIndex): several versions, mixed (simple or RRF).
- HyDEQueryTransform (LlamaIndex): HyDE with the question.

Every tool runs with the prompt it brings, over all 64 questions, measured as in compare.py
and next to the matching row by hand. Every one has a trap; the output names it. The tools
call the language model themselves: 2 to 15 minutes per command.

Usage (with the extra packages; LLM_* as in 3.3, and Qdrant):
  uv run --extra frameworks python with_frameworks.py multiquery
  uv run --extra frameworks python with_frameworks.py hyde-lc
  uv run --extra frameworks python with_frameworks.py fusion
  uv run --extra frameworks python with_frameworks.py hyde-li
"""
import ast
import contextlib
import dataclasses
import io
import logging
import sys
import time

import numpy as np
from langchain_core.embeddings import Embeddings

import compare as C  # also appends the folders from 4.10 and 4.9 to sys.path
import context_sentences as K  # noqa: E402  (from 4.10: language_model())
from measure import MODEL  # noqa: E402  (from 4.9)

HEAD = f"{'Way':<30}{'MRR':>6}{'B2100':>7}{'avg list':>10}{'s per question':>15}"


# ---------- Helpers ----------
class BgeM3(Embeddings):
    """bge-m3 as embeddings for LangChain. embed remembers vectors already computed
    (measurement from 4.10)."""

    def __init__(self, embed):
        self.embed = embed

    def embed_documents(self, texts):
        return self.embed(texts).tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def chat():
    """The language model from LLM_* (from 4.10: context_sentences.language_model) for
    LangChain. max_tokens as in rewrite.py: without a limit one HyDE passage ran into the
    time limit for us, and the command stopped after half an hour."""
    from langchain_openai import ChatOpenAI

    client, model, extra = K.language_model()
    return ChatOpenAI(model=model, base_url=str(client.base_url), api_key=client.api_key,
                      temperature=0, max_tokens=C.R.MAX_TOKENS, extra_body=extra,
                      timeout=300)


def llama_llm():
    """The same language model for LlamaIndex, as in 4.10, with the same limit."""
    from llama_index.llms.openai_like import OpenAILike

    client, model, extra = K.language_model()
    return OpenAILike(model=model, api_base=str(client.base_url), api_key=client.api_key,
                      is_chat_model=True, context_window=4096, temperature=0, timeout=300,
                      max_tokens=C.R.MAX_TOKENS, additional_kwargs={"extra_body": extra})


def llama_index(s):
    """The units as nodes in a VectorStoreIndex, with bge-m3 (as in 4.10)."""
    from huggingface_hub.constants import HF_HUB_CACHE
    from llama_index.core import VectorStoreIndex
    from llama_index.core.schema import TextNode
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    nodes = [TextNode(text=u.text, id_=str(i)) for i, u in enumerate(s.variant.units)]
    model = HuggingFaceEmbedding(model_name=MODEL, cache_folder=HF_HUB_CACHE)
    return nodes, VectorStoreIndex(nodes, embed_model=model)


def numbers(hits) -> list[int]:
    """Documents (LangChain: id) or nodes (LlamaIndex: node_id) → numbers of the units."""
    return [int(h.node.node_id) if hasattr(h, "node") else int(h.id) for h in hits]


def versions_from_log(message: str) -> list[str]:
    """"Generated queries: ['a', 'b']" → ['a', 'b']. Only read with literal_eval, never
    run: the text comes from the language model."""
    if not message.startswith("Generated queries: "):
        return []
    try:
        value = ast.literal_eval(message.split(": ", 1)[1])
    except (ValueError, SyntaxError):
        return []
    return [str(x) for x in value] if isinstance(value, list) else []


def versions_from_output(output: str) -> list[str]:
    """What QueryFusionRetriever prints after "Generated queries:" with verbose=True."""
    parts = output.split("Generated queries:\n")[1:]
    return [x.strip() for p in parts for x in p.splitlines() if x.strip()]


class Collector(logging.Handler):
    """Collects the messages of a logger."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


# ---------- Measuring and output ----------
def measured(s, name: str, rankings: list[list[int]]):
    r = C.C10.evaluate(s.variant, rankings, s.questions, s.merge)
    return dataclasses.replace(r, name=name)


def row(r, length: float, seconds: float | None) -> str:
    """avg list: how many units the tool delivers per question."""
    taken = "–" if seconds is None else f"{seconds:.1f}"
    return f"{r.name:<30}{C.per_question(r, 'MRR').mean():>6.2f}" \
           f"{np.mean(r.budget[2100]):>7.2f}{length:>10.1f}{taken:>15}"


def by_hand(s, name: str) -> str:
    """The row from compare.py: all units, seconds from rewrites.jsonl."""
    kind = C.WAYS[name][0]
    seconds = np.mean(C.seconds(s, kind)) if kind else None
    r = dataclasses.replace(s.measure(name), name=f"{name} (by hand)" if kind else name)
    return row(r, len(s.variant.units), seconds)


def command_multiquery(s) -> list[str]:
    from langchain_classic.retrievers.multi_query import MultiQueryRetriever
    from langchain_core.vectorstores import InMemoryVectorStore

    texts = [u.text for u in s.variant.units]
    store = InMemoryVectorStore(embedding=BgeM3(s.measurement.embed))
    store.add_texts(texts, ids=[str(i) for i in range(len(texts))])
    mq = MultiQueryRetriever.from_llm(retriever=store.as_retriever(), llm=chat())
    collector = Collector()  # the versions stand only in the log
    log = logging.getLogger("langchain_classic.retrievers.multi_query")
    log.setLevel(logging.INFO)
    log.addHandler(collector)
    rankings, start = [], time.time()
    for q in s.questions:
        rankings.append(numbers(mq.invoke(q["question"])))
    seconds = (time.time() - start) / len(s.questions)
    log.removeHandler(collector)
    versions = [x for m in collector.messages for x in versions_from_log(m)]
    r = measured(s, "MultiQueryRetriever", rankings)
    return ["MultiQueryRetriever: its own prompt, 3 versions, k = 4 per version",
            HEAD, by_hand(s, "no rewrite"), by_hand(s, "multi-query"),
            row(r, np.mean([len(x) for x in rankings]), seconds),
            C.C10.verdict_line("", s.measure("no rewrite"), r, "MRR"),
            f"Versions: {len(versions)} for {len(s.questions)} questions (3 each asked)",
            "Trap: hits only joined one after the other, without the question "
            "(include_original=False)"]


def command_hyde_lc(s) -> list[str]:
    from langchain_classic.chains.hyde.base import HypotheticalDocumentEmbedder
    from langchain_core.vectorstores import InMemoryVectorStore

    # no default prompt: prompt_key picks one of those that come with it
    hyde = HypotheticalDocumentEmbedder.from_llm(chat(), BgeM3(s.measurement.embed),
                                                 prompt_key="web_search")
    texts = [u.text for u in s.variant.units]
    store = InMemoryVectorStore(embedding=hyde)  # units with bge-m3, questions through HyDE
    store.add_texts(texts, ids=[str(i) for i in range(len(texts))])
    alone, with_, start = [], [], time.time()
    for q in s.questions:
        v = np.asarray(hyde.embed_query(q["question"]))  # have a passage written, embed it
        question = s.measurement.embed([q["question"]])[0]
        alone.append(numbers(store.similarity_search_by_vector(v.tolist(), k=len(texts))))
        with_.append(numbers(store.similarity_search_by_vector(
            C.normalized(v + question).tolist(), k=len(texts))))  # + question: by hand
    seconds = (time.time() - start) / len(s.questions)
    r_alone = measured(s, "HyDE embedder, passage only", alone)
    r_with = measured(s, "HyDE embedder + question", with_)
    return ["HypotheticalDocumentEmbedder: no default prompt, here \"web_search\"",
            HEAD, by_hand(s, "no rewrite"), by_hand(s, "HyDE + question"),
            row(r_alone, len(texts), seconds), row(r_with, len(texts), seconds),
            C.C10.verdict_line("", s.measure("no rewrite"), r_alone, "MRR"),
            "Trap: embeds only the passage, not the question"]


def fusion_head(default: int, same: int, questions: int) -> str:
    """same: on so many questions the question itself came back as one of the versions."""
    return (f"QueryFusionRetriever: top-k default {default} (here 10), "
            f"question as a version: {same} of {questions}")


def command_fusion(s) -> list[str]:
    from llama_index.core.retrievers import QueryFusionRetriever

    nodes, index = llama_index(s)
    llm = llama_llm()
    default = QueryFusionRetriever([index.as_retriever()], llm=llm).similarity_top_k
    results, same = [], 0
    for mode, name in (("simple", "QueryFusion, simple"),
                       ("reciprocal_rerank", "QueryFusion, RRF")):
        # num_queries=4 (the default) counts the question: three new versions
        fusion = QueryFusionRetriever([index.as_retriever(similarity_top_k=10)], llm=llm,
                                      mode=mode, similarity_top_k=10, num_queries=4,
                                      use_async=False, verbose=True)
        rankings, start = [], time.time()
        for q in s.questions:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):  # the versions stand there
                rankings.append(numbers(fusion.retrieve(q["question"])))
            if mode == "simple":
                question = " ".join(q["question"].lower().split())
                versions = versions_from_output(output.getvalue())
                same += question in [" ".join(x.lower().split()) for x in versions]
        seconds = (time.time() - start) / len(s.questions)
        r = measured(s, name, rankings)
        results.append((r, np.mean([len(x) for x in rankings]), seconds))
    return [fusion_head(default, same, len(s.questions)),
            HEAD, by_hand(s, "no rewrite"), by_hand(s, "multi-query"),
            by_hand(s, "RAG fusion"), *[row(*x) for x in results],
            C.C10.verdict_line("", s.measure("no rewrite"), results[0][0], "MRR")]


def command_hyde_li(s) -> list[str]:
    from llama_index.core.indices.query.query_transform import HyDEQueryTransform
    from llama_index.retrievers.bm25 import BM25Retriever

    nodes, index = llama_index(s)
    n = len(nodes)
    hyde = HyDEQueryTransform(llm=llama_llm(), include_original=True)
    vector = index.as_retriever(similarity_top_k=n)
    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=n, language="english")
    rankings, words, same, start = [], [], 0, time.time()
    for q in s.questions:
        # This is what TransformRetriever does: rewrite first, then search with the
        # bundle. We rewrite once and give the bundle to both retrievers.
        bundle = hyde.run(q["question"])  # passage and question stand in the bundle
        rankings.append(numbers(vector.retrieve(bundle)))
        words.append(len(bundle.custom_embedding_strs[0].split()))
        same += numbers(bm25.retrieve(bundle)) == numbers(bm25.retrieve(q["question"]))
    seconds = (time.time() - start) / len(s.questions)
    r = measured(s, "HyDEQueryTransform", rankings)
    return ["HyDEQueryTransform: include_original=True, passage and question averaged",
            HEAD, by_hand(s, "no rewrite"), by_hand(s, "HyDE + question"),
            row(r, n, seconds),
            C.C10.verdict_line("", s.measure("no rewrite"), r, "MRR"),
            f"HyDE passage: on average {np.mean(words):.0f} words, at most "
            f"{max(words)} (max_tokens {C.R.MAX_TOKENS} on the model)",
            f"Trap: BM25Retriever searches only with the question, same list on {same} of "
            f"{len(s.questions)}"]


COMMANDS = {"multiquery": command_multiquery, "hyde-lc": command_hyde_lc,
            "fusion": command_fusion, "hyde-li": command_hyde_li}


def main():
    arguments = sys.argv[1:]
    if len(arguments) == 1 and arguments[0] in COMMANDS:
        print("\n".join(COMMANDS[arguments[0]](C.Search())))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
