"""New in 9.1: our pipeline built from the building blocks of LlamaIndex, set up like ours.

Prompt, schema and decision come from assistant.py: the framework only builds the paths in
between.
"""
import argparse
import json
import os

from dotenv import load_dotenv
from huggingface_hub.constants import HF_HUB_CACHE
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.llms import ChatMessage
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.qdrant import QdrantVectorStore
from pydantic import ValidationError

from assistant import K, NOT_THERE, ROLES, RULES, Answer, numbered, supported
from bm25 import BM25, STOP_WORDS
from document import load_chunks
from hybrid import only
from index import connect, embedding_text, point_id
from recorder import Recorder, line
from rerank import CANDIDATES, MODEL

COLLECTION = "handbook_llamaindex"  # a collection of its own: LlamaIndex stores differently


def node(chunk):
    """A chunk as a TextNode. Without the templates, all metadata would stand as
    "key: value" above the text: when embedding, in BM25, in the reranker and in the
    prompt."""
    return TextNode(
        id_=point_id(chunk),  # the same ID as in our collection
        text=chunk.text,
        metadata={"provenance": chunk.provenance, "source": chunk.source,
                  "access": chunk.access},
        excluded_embed_metadata_keys=["source", "access"],
        excluded_llm_metadata_keys=["source", "access"],
        metadata_template="{value}",  # only the value, without "provenance: "
        text_template="{metadata_str}\n{content}",  # provenance line above the text
    )


def only_allowed(allowed):
    """Filter for Qdrant in the language of LlamaIndex: access must be in allowed."""
    return MetadataFilters(filters=[MetadataFilter(key="access", value=allowed,
                                                   operator=FilterOperator.IN)])


def embedding():
    # cache_folder: otherwise LlamaIndex loads bge-m3 again into a folder of its own
    return HuggingFaceEmbedding(model_name="BAAI/bge-m3", cache_folder=HF_HUB_CACHE)


def model(http_client=None):
    """Changed: chat instead of completions, temperature 0, extra_body as with us."""
    load_dotenv()
    extra = json.loads(os.environ.get("LLM_EXTRA_BODY", "{}"))
    return OpenAILike(model=os.environ["LLM_MODEL"], api_base=os.environ["LLM_BASE_URL"],
                      api_key=os.environ.get("LLM_API_KEY", "local"),
                      http_client=http_client, is_chat_model=True, temperature=0,
                      additional_kwargs={"extra_body": extra})


def reranker():
    """Orders all ten candidates; find cuts afterwards. max_length is 512 tokens here,
    8,192 with us: for chunks of up to 300 characters it makes no difference."""
    return SentenceTransformerRerank(
        model=MODEL, top_n=CANDIDATES,
        trust_remote_code=False)  # the default is True: run code from elsewhere


def store(client):
    return QdrantVectorStore(client=client, collection_name=COLLECTION)


def keyword_search(allowed):
    """BM25 from LlamaIndex, as close to ours as possible: our stop words, no stemmer,
    F-24 stays one word. Fixed are k1 = 1.5 and the stop words of the question.
    Built only from allowed chunks: its filter leaves blocked ones in (trap)."""
    return BM25Retriever.from_defaults(nodes=allowed, similarity_top_k=len(allowed),
                                       language=sorted(STOP_WORDS), skip_stemming=True,
                                       token_pattern=r"(?u)\w+(?:-\w+)*")


def check_collection(client, allowed, expected):
    """Does the collection match the handbook? Otherwise the dense search quietly
    searches the old one."""
    counted = 0
    if client.collection_exists(COLLECTION):
        counted = client.count(COLLECTION, count_filter=only(allowed)).count
    if counted != expected:
        raise SystemExit(f"'{COLLECTION}' has {counted} allowed chunks instead of "
                         f"{expected}: first python with_llamaindex.py index")


def build_collection(client):
    """All chunks into the collection of its own, blocked ones too: the filter works at
    search time."""
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    context = StorageContext.from_defaults(vector_store=store(client))
    VectorStoreIndex([node(c) for c in load_chunks()], storage_context=context,
                     embed_model=embedding())


class OurBM25(BaseRetriever):
    """Our BM25 from 4.3 as a retriever for LlamaIndex: just one method, _retrieve."""

    def __init__(self, chunks):
        super().__init__()
        self.nodes = [node(c) for c in chunks]
        self.bm25 = BM25([embedding_text(c) for c in chunks])

    def _retrieve(self, query_bundle):
        scores = self.bm25.scores(query_bundle.query_str)
        return [NodeWithScore(node=n, score=float(s)) for n, s in zip(self.nodes, scores)]


class LlamaIndexAssistant:
    def __init__(self, role="everyone", http_client=None, keywords=None):
        """keywords: a retriever of your own for the keyword search, otherwise BM25 from
        LlamaIndex."""
        allowed = ROLES[role]
        self.chunks = {point_id(c): c for c in load_chunks() if c.access in allowed}
        nodes = [node(c) for c in self.chunks.values()]
        client = connect()
        check_collection(client, allowed, len(nodes))
        index = VectorStoreIndex.from_vector_store(store(client), embed_model=embedding())
        # both lists in full: scaling to 0 to 1 goes over all chunks, as with us
        dense = index.as_retriever(similarity_top_k=len(nodes),
                                   filters=only_allowed(allowed))
        keywords = keywords or keyword_search(nodes)
        self.llm = model(http_client)
        self.search = QueryFusionRetriever(
            [dense, keywords],
            mode="relative_score",  # scale to 0 to 1, then weight
            retriever_weights=[0.9, 0.1],
            num_queries=1,  # otherwise: one more call that writes three more questions
            use_async=False,  # otherwise Qdrant would need a second, asynchronous client
            similarity_top_k=CANDIDATES,  # the first ten go to the reranker
            llm=self.llm,  # without it, LlamaIndex looks for a model in the cloud
        )
        self.reranker = reranker()

    def find(self, question, count=K):
        """As in assistant.py: the best chunks, as many as count."""
        candidates = self.search.retrieve(question)
        best = self.reranker.postprocess_nodes(candidates, query_str=question)[:count]
        return [self.chunks[n.node.node_id] for n in best]  # a blocked one: KeyError

    def ask_model(self, question, sources):
        schema = {"name": "answer", "schema": Answer.model_json_schema()}
        messages = [
            ChatMessage(role="system", content=RULES),
            ChatMessage(role="user",
                        content=f"Sources:\n\n{sources}\n\nQuestion: {question}"),
        ]
        response = self.llm.chat(messages, response_format={"type": "json_schema",
                                                            "json_schema": schema})
        try:
            return Answer.model_validate_json(response.message.content)
        except ValidationError:
            return Answer(evidence=[], in_handbook=False, answer="")  # in doubt: not there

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


def show_trap(question="How long is the probation period?", shown=3):
    """BM25 alone, from all chunks, with a filter on "everyone". The list as long as there
    are allowed chunks, as in our pipeline: what is in it?"""
    chunks = load_chunks()
    allowed = sum(c.access == "everyone" for c in chunks)
    bm25 = BM25Retriever.from_defaults(nodes=[node(c) for c in chunks],
                                       similarity_top_k=allowed,
                                       filters=only_allowed(["everyone"]))
    hits = bm25.retrieve(question)
    for place, n in enumerate(hits[:shown], 1):
        data = n.node.metadata
        print(f"  {place}  {n.score:.2f}  {data['access']:<12} {data['provenance']}")
    blocked = [(place, n) for place, n in enumerate(hits, 1)
               if n.node.metadata["access"] != "everyone"]
    print(f"blocked among the {len(hits)}: {len(blocked)}, "
          f"at places {[place for place, _ in blocked]}")
    return [n for _, n in blocked]


def main():
    p = argparse.ArgumentParser(description="Our pipeline with LlamaIndex")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="create the collection of its own in Qdrant")
    commands.add_parser("trap", help="the filter of BM25 put to the test")
    a = commands.add_parser("ask")
    a.add_argument("text")
    a.add_argument("--role", choices=ROLES, default="everyone")
    commands.add_parser("clean-up", help="delete the collection of 9.1")
    args = p.parse_args()
    if args.command == "index":
        build_collection(connect())
        print(f"{connect().count(COLLECTION).count} points in '{COLLECTION}'")
    elif args.command == "trap":
        show_trap()
    elif args.command == "clean-up":
        connect().delete_collection(COLLECTION)
    else:
        recorder = Recorder()
        assistant = LlamaIndexAssistant(args.role, recorder.client())
        text, chunks = assistant.answer(args.text)
        print(f"Answer: {text}")
        for n, c in enumerate(chunks, 1):
            print(f"  [{n}] {c.source} › {c.provenance}")
        for entry in recorder.collect():
            print(f"  {line(entry)}")


if __name__ == "__main__":
    main()
