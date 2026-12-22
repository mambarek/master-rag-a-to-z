"""New in 9.1: our pipeline built from the building blocks of LangChain, set up like ours.

Prompt, schema and decision come from assistant.py: the framework only builds the paths in
between.
"""
import argparse
import json
import os

from dotenv import load_dotenv
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore

from assistant import K, NOT_THERE, ROLES, RULES, Answer, numbered, supported
from bm25 import words as tokenize
from document import load_chunks
from hybrid import only
from index import COLLECTION, connect, embedding_text, point_id
from recorder import Recorder, line
from rerank import CANDIDATES, MODEL

PROMPT = ChatPromptTemplate.from_messages([
    ("system", RULES),
    ("user", "Sources:\n\n{sources}\n\nQuestion: {question}"),  # as in assistant.py
])


def as_document(chunk):
    """A chunk as a Document: the text with the provenance line, the ID in the metadata."""
    return Document(page_content=embedding_text(chunk),
                    metadata={"_id": point_id(chunk)})


def embedding():
    return HuggingFaceEmbeddings(model_name="BAAI/bge-m3",
                                 encode_kwargs={"normalize_embeddings": True})


def model(http_client=None):
    """As in 7.2: temperature 0 and extra_body set by ourselves."""
    load_dotenv()
    return ChatOpenAI(model=os.environ["LLM_MODEL"], base_url=os.environ["LLM_BASE_URL"],
                      api_key=os.environ.get("LLM_API_KEY", "local"), temperature=0,
                      extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
                      http_client=http_client)


def reranker():
    """Orders all ten candidates; find cuts afterwards."""
    return CrossEncoderReranker(model=HuggingFaceCrossEncoder(model_name=MODEL),
                                top_n=CANDIDATES)


def check_collection(client, allowed, expected):
    """Does our collection match the handbook? Otherwise the dense search quietly searches
    the old one."""
    counted = 0
    if client.collection_exists(COLLECTION):
        counted = client.count(COLLECTION, count_filter=only(allowed)).count
    if counted != expected:
        raise SystemExit(f"'{COLLECTION}' has {counted} allowed chunks instead of "
                         f"{expected}: first python index.py")


class LangChainAssistant:
    def __init__(self, role="everyone", http_client=None):
        allowed = ROLES[role]
        permitted = [c for c in load_chunks() if c.access in allowed]
        self.chunks = {point_id(c): c for c in permitted}
        client = connect()
        check_collection(client, allowed, len(permitted))
        # our collection from 4.1: LangChain reads only the text, of the metadata only _id
        vectors = QdrantVectorStore(client=client, collection_name=COLLECTION,
                                    embedding=embedding(), content_payload_key="text")
        dense = vectors.as_retriever(search_kwargs={"k": len(permitted),
                                                    "filter": only(allowed)})
        # BM25 has no filter: build it only from allowed chunks. Splitting and k1 as with
        # us, otherwise it only splits at spaces: "F-24?" is then not "F-24"
        keywords = BM25Retriever.from_documents(
            [as_document(c) for c in permitted], k=len(permitted), preprocess_func=tokenize,
            bm25_params={"k1": 1.2, "b": 0.75})
        self.search = EnsembleRetriever(
            retrievers=[dense, keywords],
            weights=[0.9, 0.1],  # weighted RRF; it cannot mix scores
            id_key="_id",  # otherwise only the same text counts as the same chunk
        )
        self.reranker = reranker()
        self.chain = PROMPT | model(http_client).with_structured_output(
            Answer, method="json_schema",
            include_raw=True)  # an error in the JSON as a result, not as an exception

    def find(self, question, count=K):
        """As in assistant.py: the best chunks, as many as count."""
        candidates = self.search.invoke(question)[:CANDIDATES]  # the ensemble does not cut
        # back to our chunks through the ID: the reranker sees the provenance line
        texts = [as_document(self.chunks[d.metadata["_id"]]) for d in candidates]
        best = self.reranker.compress_documents(texts, question)[:count]
        return [self.chunks[d.metadata["_id"]] for d in best]

    def ask_model(self, question, sources):
        result = self.chain.invoke({"sources": sources, "question": question})
        return result["parsed"] or Answer(evidence=[], in_handbook=False, answer="")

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


class OurSearch(BaseRetriever):
    """The way without classic and community: our search as a retriever for LangChain."""
    assistant: object  # something with find(question), for example our assistant

    def _get_relevant_documents(self, query, *, run_manager=None):
        return [as_document(c) for c in self.assistant.find(query)]


def main():
    p = argparse.ArgumentParser(description="Our pipeline with LangChain")
    commands = p.add_subparsers(dest="command", required=True)
    a = commands.add_parser("ask")
    a.add_argument("text")
    a.add_argument("--role", choices=ROLES, default="everyone")
    o = commands.add_parser("our-search", help="our search as a retriever for LangChain")
    o.add_argument("text")
    args = p.parse_args()
    if args.command == "our-search":
        from assistant import Assistant
        for d in OurSearch(assistant=Assistant()).invoke(args.text):
            print(d.page_content.splitlines()[0])
        return
    recorder = Recorder()
    assistant = LangChainAssistant(args.role, recorder.client())
    text, chunks = assistant.answer(args.text)
    print(f"Answer: {text}")
    for n, c in enumerate(chunks, 1):
        print(f"  [{n}] {c.source} › {c.provenance}")
    for entry in recorder.collect():
        print(f"  {line(entry)}")


if __name__ == "__main__":
    main()
