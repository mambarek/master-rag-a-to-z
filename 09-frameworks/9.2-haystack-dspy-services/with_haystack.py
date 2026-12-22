"""New in 9.2: our pipeline with Haystack, set up like ours.

Haystack builds everything from components (building blocks) that you connect in a pipeline.
Two pipelines: one searches (find), one answers (decide). Prompt, schema and decision come
from assistant.py.
"""
import os

# Before the first import of Haystack: otherwise it sends usage data to its maker.
os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "False")

import argparse
import json

from dotenv import load_dotenv
from haystack import Document, Pipeline, component
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.joiners import DocumentJoiner
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.core.errors import PipelineRuntimeError
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.dataclasses import ChatMessage
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from haystack_integrations.components.embedders.sentence_transformers import (
    SentenceTransformersDocumentEmbedder, SentenceTransformersTextEmbedder)
from haystack_integrations.components.rankers.sentence_transformers import (
    SentenceTransformersSimilarityRanker)
from haystack_integrations.components.retrievers.qdrant import (
    QdrantEmbeddingRetriever)
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from openai import LengthFinishReasonError
from pydantic import ValidationError

from assistant import K, NOT_THERE, ROLES, RULES, Answer, numbered, supported
from bm25 import BM25
from document import load_chunks
from hybrid import weighted
from index import connect, embedding_text, point_id
from recorder import Recorder, line
from rerank import CANDIDATES, MODEL

COLLECTION = "handbook_haystack"  # a collection of its own: Haystack stores differently
DIM = 1024  # bge-m3; the default would be 768
ONLY_PURCHASING = {"field": "meta.source", "operator": "==", "value": "purchasing.md"}


def as_document(chunk):
    """A chunk as a Document: our text in content, the rest in meta."""
    return Document(id=point_id(chunk), content=embedding_text(chunk),
                    meta={"id": point_id(chunk), "source": chunk.source,
                          "provenance": chunk.provenance, "access": chunk.access})


def only_allowed(allowed):
    """The permission filter in the language of Haystack: access must be in allowed."""
    return {"field": "meta.access", "operator": "in", "value": allowed}


def with_permissions(allowed, filter_):
    """A filter at call time replaces the one from the constructor. So combine them
    ourselves."""
    if filter_ is None:
        return only_allowed(allowed)
    return {"operator": "AND", "conditions": [only_allowed(allowed), filter_]}


def qdrant_store(**location):
    """Without a location the Qdrant server; in tests location=":memory:"."""
    load_dotenv()
    location = location or {"url": os.getenv("QDRANT_URL", "http://localhost:6333")}
    return QdrantDocumentStore(**location, index=COLLECTION, embedding_dim=DIM,
                               progress_bar=False)


def text_embedder(defaults=False):
    if defaults:  # only the model name: the default model has 768 dimensions, not 1024
        return SentenceTransformersTextEmbedder(model="BAAI/bge-m3")
    return SentenceTransformersTextEmbedder(model="BAAI/bge-m3", normalize_embeddings=True,
                                            progress_bar=False)


def document_embedder():
    return SentenceTransformersDocumentEmbedder(model="BAAI/bge-m3",
                                                normalize_embeddings=True,
                                                progress_bar=False)


def ranker(defaults=False):
    if defaults:
        return SentenceTransformersSimilarityRanker(model=MODEL)
    return SentenceTransformersSimilarityRanker(model=MODEL, top_k=CANDIDATES)


def build_collection(store):
    """All chunks into the collection of its own, blocked ones too: the filter works at
    search time."""
    store.delete_all_documents(recreate_index=True)
    embedder = document_embedder()
    embedder.warm_up()
    documents = embedder.run([as_document(c) for c in load_chunks()])["documents"]
    return store.write_documents(documents, policy=DuplicatePolicy.OVERWRITE)


def check_collection(store, allowed, expected):
    """Does the collection match the handbook? Otherwise the dense search quietly
    searches the old one."""
    counted = store.count_documents_by_filter(only_allowed(allowed))
    if counted != expected:
        raise SystemExit(f"'{COLLECTION}' has {counted} allowed chunks instead of "
                         f"{expected}: first python with_haystack.py index")


@component
class OurBM25:
    """Our BM25 from 4.3 as a component: one score per allowed chunk."""

    def __init__(self, chunks):
        self.documents = [as_document(c) for c in chunks]
        self.bm25 = BM25([embedding_text(c) for c in chunks])

    @component.output_types(documents=list[Document])
    def run(self, query: str):
        scores = self.bm25.scores(query)
        return {"documents": [Document(id=d.id, content=d.content, meta=d.meta,
                                       score=float(s))
                              for d, s in zip(self.documents, scores)]}


@component
class WeightedFusion:
    """Like hybrid.weighted: both lists to 0 to 1, then 90 to 10. Only the first ten go
    on to the ranker, as in rerank.rerank."""

    def __init__(self, ids, weight=0.9, candidates=CANDIDATES):
        self.ids, self.weight, self.candidates = ids, weight, candidates

    def scores(self, documents):
        position = {id_: n for n, id_ in enumerate(self.ids)}
        scores = [0.0] * len(self.ids)
        for d in documents:
            scores[position[d.meta["id"]]] = d.score  # a foreign chunk would be a KeyError
        return scores

    @component.output_types(documents=list[Document])
    def run(self, dense: list[Document], keywords: list[Document]):
        import numpy as np
        by_id = {d.meta["id"]: d for d in keywords + dense}
        order = weighted(np.array(self.scores(dense)), np.array(self.scores(keywords)),
                         self.weight)[: self.candidates]
        return {"documents": [by_id[self.ids[i]] for i in order]}


def build_search(store, allowed, chunks, embedder, ranker_, defaults=False):
    """The search as a pipeline: embed the question, two lists, join them, ranker."""
    search = Pipeline()
    search.add_component("embedder", embedder)
    search.add_component("ranker", ranker_)
    if defaults:  # our layout with the defaults of the components
        keyword_store = InMemoryDocumentStore()  # BM25L, without stop words
        keyword_store.write_documents([as_document(c) for c in chunks])
        search.add_component("dense", QdrantEmbeddingRetriever(
            store, filters=only_allowed(allowed)))
        search.add_component("keywords", InMemoryBM25Retriever(keyword_store))
        search.add_component("joiner", DocumentJoiner())  # concatenate: both lists
        search.connect("dense.documents", "joiner.documents")
        search.connect("keywords.documents", "joiner.documents")
        search.connect("joiner.documents", "ranker.documents")
    else:
        # top_k: all allowed chunks, the scaling goes over all of them, as with us
        search.add_component("dense", QdrantEmbeddingRetriever(
            store, filters=only_allowed(allowed), top_k=len(chunks)))
        search.add_component("keywords", OurBM25(chunks))
        search.add_component("fusion", WeightedFusion([point_id(c) for c in chunks]))
        search.connect("dense.documents", "fusion.dense")
        search.connect("keywords.documents", "fusion.keywords")
        search.connect("fusion.documents", "ranker.documents")
    search.connect("embedder.embedding", "dense.query_embedding")
    return search


def prompt_builder():
    """The same two messages as in assistant.py, as a template with Jinja placeholders.
    Every variable is required: if one is missing, there is an error instead of an empty
    text."""
    return ChatPromptBuilder(template=[
        ChatMessage.from_system(RULES),
        ChatMessage.from_user("Sources:\n\n{{ sources }}\n\nQuestion: {{ question }}"),
    ], required_variables="*")  # explicit, even though it is the default


def generator(http_client_kwargs=None):
    """Everything explicit: without settings Haystack would take a model in the cloud, the
    key from the provider's variable, a 30 s timeout and 5 retries."""
    load_dotenv()
    schema = {"name": "answer", "schema": Answer.model_json_schema()}
    return OpenAIChatGenerator(
        model=os.environ["LLM_MODEL"], api_base_url=os.environ["LLM_BASE_URL"],
        api_key=Secret.from_env_var("LLM_API_KEY"),  # our variable
        generation_kwargs={
            "temperature": 0,
            "extra_body": json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
            "response_format": {"type": "json_schema", "json_schema": schema},
        },
        timeout=600, max_retries=2,
        http_client_kwargs=http_client_kwargs)


def hooks(recorder):
    """The hooks of the recorder for the HTTP client that the generator builds itself."""
    return {"event_hooks": {"request": [recorder.sent],
                            "response": [recorder.received]}}


def build_answer(generator_):
    """The answer as a pipeline: build the prompt, ask the model."""
    answering = Pipeline()
    answering.add_component("prompt", prompt_builder())
    answering.add_component("generator", generator_)
    answering.connect("prompt.prompt", "generator.messages")
    return answering


class HaystackAssistant:
    def __init__(self, role="everyone", defaults=False, http_client_kwargs=None,
                 store=None):
        """defaults: our layout with the defaults of the components, only for
        measurement A."""
        allowed = ROLES[role]
        self.chunks = {point_id(c): c for c in load_chunks() if c.access in allowed}
        store = store or qdrant_store()
        check_collection(store, allowed, len(self.chunks))
        self.search = build_search(store, allowed, list(self.chunks.values()),
                                   text_embedder(defaults), ranker(defaults), defaults)
        self.http_client_kwargs = http_client_kwargs
        self.answering = None
        self.read_error = False  # the last answer could not be read

    def find(self, question, count=K):
        """As in assistant.py: the best chunks, as many as count."""
        result = self.search.run({"embedder": {"text": question},
                                  "keywords": {"query": question},
                                  "ranker": {"query": question}})
        best = result["ranker"]["documents"][:count]
        return [self.chunks[d.meta["id"]] for d in best]  # a blocked one: KeyError

    def ask_model(self, question, sources):
        if self.answering is None:  # only here: the search alone needs no model
            self.answering = build_answer(generator(self.http_client_kwargs))
        self.read_error = False
        empty = Answer(evidence=[], in_handbook=False, answer="")  # in doubt: not there
        try:
            result = self.answering.run({"prompt": {"sources": sources,
                                                    "question": question}})
        except PipelineRuntimeError as error:  # Haystack wraps every error in it
            if isinstance(error.__cause__, LengthFinishReasonError):  # cut off
                self.read_error = True
                return empty
            raise error.__cause__ or error  # an APIError, say: costs only this case
        try:
            return Answer.model_validate_json(result["generator"]["replies"][0].text)
        except ValidationError:
            self.read_error = True
            return empty

    def decide(self, question, sources):
        """As in assistant.py: the code decides, not the model."""
        a = self.ask_model(question, sources)
        if a.in_handbook and supported(a.evidence, sources):
            return a.answer, a
        return NOT_THERE, a

    def answer(self, question):
        chunks = self.find(question)
        text, _ = self.decide(question, numbered(chunks))
        return text, chunks


def show_filter(store=None, question="supplier"):
    """For the video: a filter at call time, once alone, once with with_permissions."""
    store = store or qdrant_store()
    embedder = text_embedder()
    embedder.warm_up()
    vector = embedder.run(question)["embedding"]
    allowed = ROLES["everyone"]
    retriever = QdrantEmbeddingRetriever(store, filters=only_allowed(allowed), top_k=10)
    blocked = {}
    for name, filter_ in (("only purchasing.md", ONLY_PURCHASING),
                          ("with_permissions", with_permissions(allowed, ONLY_PURCHASING))):
        hits = retriever.run(query_embedding=vector, filters=filter_)["documents"]
        print(f"{name}:")
        for d in hits:
            print(f"  {d.score:.2f}  {d.meta['access']:<12} {d.meta['provenance']}")
        blocked[name] = [d for d in hits if d.meta["access"] not in allowed]
        print(f"  blocked: {len(blocked[name])}")
    return blocked


def compare(question):
    """For the video: the ten chunks, set up like ours and with the defaults."""
    ours = HaystackAssistant("everyone").find(question, count=CANDIDATES)
    defaults = HaystackAssistant("everyone", defaults=True).find(question, count=CANDIDATES)
    print(f"Question: {question}")
    print(f"{'':3}{'set up like ours':45}with the defaults")
    for place, (a, b) in enumerate(zip(ours, defaults), 1):
        print(f"{place:<3}{a.provenance[:43]:45}{b.provenance[:43]}")


def main():
    p = argparse.ArgumentParser(description="Our pipeline with Haystack")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="create the collection of its own in Qdrant")
    commands.add_parser("filter-trap",
                        help="a filter at call time, without and with permissions")
    c = commands.add_parser("compare", help="set up like ours against the defaults")
    c.add_argument("text")
    a = commands.add_parser("ask")
    a.add_argument("text")
    a.add_argument("--role", choices=ROLES, default="everyone")
    commands.add_parser("clean-up", help="delete the collection of 9.2")
    args = p.parse_args()
    if args.command == "index":
        print(f"{build_collection(qdrant_store())} chunks in '{COLLECTION}'")
    elif args.command == "filter-trap":
        show_filter()
    elif args.command == "compare":
        compare(args.text)
    elif args.command == "clean-up":
        connect().delete_collection(COLLECTION)  # only ours, not "handbook"
    else:
        recorder = Recorder()
        assistant = HaystackAssistant(args.role, http_client_kwargs=hooks(recorder))
        text, chunks = assistant.answer(args.text)
        print(f"Answer: {text}")
        for n, c in enumerate(chunks, 1):
            print(f"  [{n}] {c.source} › {c.provenance}")
        for entry in recorder.collect():
            print(f"  {line(entry)}")


if __name__ == "__main__":
    main()
