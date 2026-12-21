"""Lesson 4.10, optional: the same three ways with tools from practice.

- ParentDocumentRetriever (LangChain, package langchain-classic): search small, deliver
  big.
- SentenceWindowNodeParser with MetadataReplacementPostProcessor (LlamaIndex): search a
  sentence, deliver its neighbours.
- DocumentContextExtractor (LlamaIndex): context sentences from the language model.

Measured as in compare.py, every tool next to the matching row by hand. Every one has a
trap; the output names it.

Usage (with the extra packages; parent and window need Qdrant, context needs LLM_*):
  uv run --extra frameworks python with_frameworks.py parent
  uv run --extra frameworks python with_frameworks.py window
  uv run --extra frameworks python with_frameworks.py context
"""
import dataclasses
import logging
import sys

import numpy as np
from langchain_core.embeddings import Embeddings
from llama_index.core.schema import MetadataMode

import compare as C
import context_sentences as K
import units as U  # also appends the folder from 4.9 to sys.path
from chunking import n_tokens, number, tokenizer

# Our task from context_sentences.py without document and chunk (the tool sends those).
OURS = K.TASK.split("</chunk>\n", 1)[1]


# ---------- ParentDocumentRetriever ----------
class BgeM3(Embeddings):
    """The model that is loaded already, as embeddings for LangChain."""

    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, batch_size=8).tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def parent_retriever(texts: dict, model, k=None):
    """Parents: the same provisions as structure 512, as finished documents
    (parent_splitter stays empty). Only the body is split, the header line is in the
    metadata: the children have 128 tokens without a header line, like "parent-child no
    header". k: how many children the search fetches; without it the default (4)."""
    from langchain_classic.retrievers import ParentDocumentRetriever
    from langchain_core.documents import Document
    from langchain_core.stores import InMemoryStore
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    children = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer(), chunk_size=128, chunk_overlap=0)
    retriever = ParentDocumentRetriever(
        vectorstore=InMemoryVectorStore(BgeM3(model)), docstore=InMemoryStore(),
        child_splitter=children, search_kwargs={} if k is None else {"k": k})
    v = U.structure(texts)
    parents = [Document(page_content=p.text,
                        metadata={"source": s, "no": no, "header": p.header})
               for s, parts in v.parts.items() for no, p in enumerate(parts)]
    retriever.add_documents(parents, ids=[f"{d.metadata['source']}:{d.metadata['no']}"
                                          for d in parents])
    return retriever, v


def parent_ranking(parents, v) -> list[int]:
    """The delivered parents as numbers of the units of structure 512."""
    number_of = {(u.source, u.positions[0]): i for i, u in enumerate(v.units)}
    return [number_of[d.metadata["source"], d.metadata["no"]] for d in parents]


def command_parent(m) -> list[str]:
    lines = [C.HEAD]
    for name, k in (("LangChain without k", None), ("LangChain k = all", 10_000)):
        retriever, v = parent_retriever(m.texts, m.model, k)
        children = [d["text"] for d in retriever.vectorstore.store.values()]
        lists = [parent_ranking(retriever.invoke(q["question"]), v) for q in m.questions]
        result = C.evaluate(dataclasses.replace(v, name=name), lists, m.questions)
        tok_children = float(np.mean([n_tokens(child) for child in children]))
        # the table shows the children: they are searched
        result = dataclasses.replace(result, chunks=len(children), mean_tokens=tok_children)
        lines.append(C.row(result))
        if k is None:  # how many parents and tokens arrive without k?
            count = np.mean([len(x) for x in lists])
            delivered = [v.units[i] for x in lists for i in x]
            total = sum(U.tokens(v.parts[u.source][u.positions[0]]) for u in delivered)
    lines.append(C.row(m.measure("parent-child no header")))
    lines.append(f"Without k: only 4 children, on average {count:.1f} parents with "
                 f"{number(round(total / len(m.questions)))} of 2,100 tokens.")
    return lines


# ---------- SentenceWindowNodeParser ----------
def llama_embedding():
    """bge-m3 for LlamaIndex. cache_folder: otherwise LlamaIndex looks for the model in a
    folder of its own and downloads it a second time (offline it stops)."""
    from huggingface_hub.constants import HF_HUB_CACHE
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=C.MODEL, cache_folder=HF_HUB_CACHE)


def window_nodes(texts: dict):
    """One node per sentence (sentence splitter of NLTK); the field window holds two
    sentences before and after. The file is in the metadata, but not in the embedded
    text."""
    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceWindowNodeParser

    parser = SentenceWindowNodeParser.from_defaults(window_size=2)
    documents = [Document(text=t, metadata={"source": s},
                          excluded_embed_metadata_keys=["source"],
                          excluded_llm_metadata_keys=["source"]) for s, t in texts.items()]
    return parser.get_nodes_from_documents(documents)


def window_variant(nodes, name="LlamaIndex window ±2") -> U.Variant:
    """The sentence is searched, the window delivered: separately, as LlamaIndex delivers
    it."""
    parts, units = {}, []
    for node in nodes:
        s = node.metadata["source"]
        parts.setdefault(s, []).append(U.Part("", node.metadata["window"]))
        units.append(U.Unit(s, node.get_content(metadata_mode=MetadataMode.EMBED),
                            (len(parts[s]) - 1,)))
    return U.Variant(name, units, parts)


def command_window(m) -> list[str]:
    from llama_index.core import VectorStoreIndex
    from llama_index.core.postprocessor import MetadataReplacementPostProcessor

    nodes = window_nodes(m.texts)
    v = window_variant(nodes)
    index = VectorStoreIndex(nodes, embed_model=llama_embedding())
    search = index.as_retriever(similarity_top_k=len(nodes))
    replace = MetadataReplacementPostProcessor(target_metadata_key="window")
    number_of = {node.node_id: i for i, node in enumerate(nodes)}
    lists = []
    for q in m.questions:
        hits = replace.postprocess_nodes(search.retrieve(q["question"]))  # text → window
        lists.append([number_of[h.node.node_id] for h in hits])
    r = C.evaluate(v, lists, m.questions, merge=False)
    headings = sum(node.metadata["original_text"].lstrip().startswith("#")
                   for node in nodes)
    return [C.HEAD, C.row(r), C.row(m.measure("window ±2 separate")),
            C.row(m.measure("window ±2")),
            f"LlamaIndex: {number(len(nodes))} sentences (NLTK does not split at line "
            f"ends), {headings} with a heading.",
            "Overlapping windows are not merged: the same sentences come twice."]


# ---------- DocumentContextExtractor ----------
def context_llamaindex(texts: dict, llm, max_context_length=1000, only=None,
                       prompt=None) -> dict:
    """Context sentences with the tool: (file, number) → sentence, empty if it failed.
    only: which chunks (file, number); without it all. prompt: an instruction of your
    own instead of the tool's."""
    from llama_index.core.extractors import DocumentContextExtractor
    from llama_index.core.schema import Document, NodeRelationship, TextNode
    from llama_index.core.storage.docstore import SimpleDocumentStore

    docstore, nodes, places = SimpleDocumentStore(), [], []
    for s, text in texts.items():
        document = Document(text=text, doc_id=s)
        docstore.add_documents([document])
        for no, p in enumerate(U.provision_parts(text, 512)):
            if only is None or (s, no) in only:
                nodes.append(TextNode(text=p.text, relationships={
                    NodeRelationship.SOURCE: document.as_related_node_info()}))
                places.append((s, no))
    own = {"prompt": prompt} if prompt else {}
    extractor = DocumentContextExtractor(docstore=docstore, llm=llm, max_output_tokens=200,
                                         max_context_length=max_context_length,
                                         show_progress=False, **own)
    metadata = extractor.extract(nodes)
    return {place: " ".join(md.get("context", "").split())
            for place, md in zip(places, metadata)}


class Collector(logging.Handler):
    """Catches the warnings of the tool instead of writing them at length into the
    terminal."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def command_context(texts: dict) -> list[str]:
    from llama_index.llms.openai_like import OpenAILike

    client, model, extra = K.language_model()  # checks LLM_*
    llm = OpenAILike(model=model, api_base=str(client.base_url), api_key=client.api_key,
                     is_chat_model=True, context_window=4096, temperature=0,
                     additional_kwargs={"extra_body": extra})
    collector = Collector()
    logging.getLogger().addHandler(collector)
    small = {"carers_leave.md": texts["carers_leave.md"]}
    show = [no for file, no in K.SHOW]
    tool = context_llamaindex(small, llm, max_context_length=4000,
                              only={("carers_leave.md", no) for no in show})
    ours = context_llamaindex(small, llm, max_context_length=4000,
                              only={("carers_leave.md", show[1])}, prompt=OURS)
    last = len(U.provision_parts(texts["working_time.md"], 512)) - 1
    big = context_llamaindex({"working_time.md": texts["working_time.md"]}, llm,
                             max_context_length=1000, only={("working_time.md", last)})
    logging.getLogger().removeHandler(collector)
    headers = {(s, no): p.header for s in ("carers_leave.md", "working_time.md")
               for no, p in enumerate(U.provision_parts(texts[s], 512))}

    def line(place, sentence):
        return U.shorten(f"  {U.short(headers[place])}: {sentence or '(no context)'}")

    warnings = sum("too large" in w for w in collector.messages)
    size = number(n_tokens(texts["carers_leave.md"]))
    lines = [f"CLR ({size} tokens), three chunks, the tool's own prompt:"]
    lines += [line(place, sentence) for place, sentence in tool.items()]
    lines += ["The same second chunk with our prompt (prompt=OURS):"]
    lines += [line(place, sentence) for place, sentence in ours.items()]
    lines += [f"WTR ({number(n_tokens(texts['working_time.md']))} tokens), limit 1,000: "
              f"{warnings} warning in the log, everything is sent anyway."]
    lines += [line(place, sentence) for place, sentence in big.items()]
    return lines


def main():
    command = sys.argv[1:]
    if command == ["context"]:
        print("\n".join(command_context(U.read_laws())))
    elif command in (["parent"], ["window"]):
        m = C.Measurement()
        print("\n".join(command_parent(m) if command == ["parent"] else command_window(m)))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
