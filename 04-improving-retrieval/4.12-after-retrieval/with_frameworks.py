"""Lesson 4.12, optional: building blocks from practice for the time after the search.

- LongContextReorder (LangChain and LlamaIndex): the edges order, as edges().
- EmbeddingsFilter with ContextualCompressionRetriever over QdrantVectorStore (LangChain):
  keep or drop whole chunks.
- LLMChainExtractor (LangChain): one call per chunk, the model writes the extract.
- SentenceEmbeddingOptimizer (LlamaIndex): sentences by similarity, with neighbours.

Every building block has a trap; the output names it. The LangChain blocks depend on the
package langchain-community, which is no longer maintained: importing it gives a warning.

Usage (with the extra packages; LLM_* as in 3.3, and Qdrant):
  uv run --extra frameworks python with_frameworks.py reorder     # seconds, no model
  uv run --extra frameworks python with_frameworks.py filter      # 64 questions, no LLM
  uv run --extra frameworks python with_frameworks.py extractor   # one question, ~30 s
  uv run --extra frameworks python with_frameworks.py optimizer   # one chunk, no LLM
"""
import sys
import textwrap
import time
import warnings

from langchain_core.embeddings import Embeddings

import after_retrieval as A  # lies next to it; appends the folders from 4.10 and 4.9
from measure import MODEL  # from 4.9: bge-m3

U, K = A.U, A.K
THRESHOLD = 0.5


# ---------- Helpers ----------
class BgeM3(Embeddings):
    """bge-m3 as embeddings for LangChain, as in 4.11. embed remembers vectors already
    computed (measurement from 4.10)."""

    def __init__(self, embed):
        self.embed = embed

    def embed_documents(self, texts):
        return self.embed(texts).tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def chat():
    """The language model from LLM_* for LangChain, with LLM_EXTRA_BODY: so qwen3:8b does
    not think, otherwise the thinking ends up in the extract."""
    from langchain_openai import ChatOpenAI

    client, model, extra = K.language_model()
    return ChatOpenAI(model=model, base_url=str(client.base_url), api_key=client.api_key,
                      temperature=0, max_tokens=1000, extra_body=extra, timeout=300)


def with_warning(do_import) -> tuple[object, str]:
    """Runs the import and returns the first warning as text. Python does not show this
    DeprecationWarning otherwise, because it arises inside a package."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = do_import()
    texts = [str(w.message) for w in seen if "langchain-community" in str(w.message)]
    return result, (texts[0].split(". ")[0] + ".") if texts else ""


# ---------- reorder ----------
def order_langchain(n: int) -> list[int]:
    """LangChain trusts the input: the list must already be sorted by rank."""
    from langchain_community.document_transformers import LongContextReorder
    from langchain_core.documents import Document

    docs = [Document(page_content=str(rank)) for rank in range(1, n + 1)]
    return [int(d.page_content) for d in LongContextReorder().transform_documents(docs)]


def order_llamaindex(n: int) -> list[int]:
    """LlamaIndex sorts by the score itself; the input may be mixed up."""
    from llama_index.core.postprocessor import LongContextReorder
    from llama_index.core.schema import NodeWithScore, TextNode

    nodes = [NodeWithScore(node=TextNode(text=str(rank)), score=1 - rank / 100)
             for rank in reversed(range(1, n + 1))]  # the wrong way round on purpose
    return [int(x.node.text) for x in LongContextReorder().postprocess_nodes(nodes)]


def command_reorder() -> list[str]:
    def do_import():
        import langchain_community.document_transformers  # noqa: F401

    _, warning = with_warning(do_import)
    lines = [f"{'Chunks':>6}  {'LangChain (rank)':<24}{'LlamaIndex':>11}{'edges':>9}"]
    for n in (4, 5, 6, 7, 10):
        lc, li = order_langchain(n), order_llamaindex(n)
        by_hand = A.edges(list(range(1, n + 1)))
        lines.append(f"{n:>6}  {' '.join(map(str, lc)):<24}"
                     f"{'same' if li == lc else 'different':>11}"
                     f"{'same' if by_hand == lc else 'different':>9}")
    if warning:
        lines.append(textwrap.shorten(f"Warning: {warning}", 86, placeholder=" …"))
    return lines


# ---------- filter ----------
def whole_above(run, no: int, threshold: float) -> list[str]:
    """By hand: the whole chunks of "best first" whose vector is at least as similar to
    the question as threshold. Whole chunks, not sentences."""
    chunks = run.chunks("best first", no)
    vectors = run.measurement.embed(chunks)
    question = run.question_vectors[no - 1]
    return [t for t, v in zip(chunks, vectors) if float(v @ question) >= threshold]


def filter_lines(values: dict[str, tuple[int, float]], unchanged: int, n: int) -> list[str]:
    """values: row name → (evidence in context, tokens on average). unchanged: questions on
    which the filter with defaults kept all chunks."""
    head = (f"{f'Context ({n} questions)':<36}{'evidence in context':>20}"
            f"{'bge tokens avg':>16}")
    lines = [head]
    lines += [f"{name:<36}{evidence:>20}{A.number(tokens):>16}"
              for name, (evidence, tokens) in values.items()]
    lines.append(f"Defaults: nothing dropped for {unchanged} of {n} questions "
                 "(k = 20, no threshold)")
    return lines


def command_filter(run, threshold=THRESHOLD) -> list[str]:
    """EmbeddingsFilter over QdrantVectorStore, with the defaults and with a threshold,
    next to the rows by hand. The retriever delivers as many chunks per question as by
    hand."""
    from langchain_classic.retrievers import ContextualCompressionRetriever
    from langchain_classic.retrievers.document_compressors import EmbeddingsFilter
    from langchain_qdrant import QdrantVectorStore

    emb = BgeM3(run.measurement.embed)
    store = QdrantVectorStore.from_texts(  # in the memory of this process, only for here
        [u.text for u in run.large.units], emb, location=":memory:",
        collection_name="with_frameworks")
    ways = {"defaults": EmbeddingsFilter(embeddings=emb),
            "threshold": EmbeddingsFilter(embeddings=emb, similarity_threshold=threshold)}
    t = f"{threshold:.2f}"
    chunks = {"by hand: whole chunks, budget 2,100": [], "EmbeddingsFilter, defaults": [],
              f"EmbeddingsFilter, threshold {t}": [], f"by hand: whole chunks ≥ {t}": [],
              f"by hand: sentences ≥ {t}": []}
    names, unchanged = list(chunks), 0
    for no, q in enumerate(run.questions, 1):
        by_hand = run.chunks("best first", no)
        result = {}
        for way, filt in ways.items():
            retriever = ContextualCompressionRetriever(
                base_compressor=filt,
                base_retriever=store.as_retriever(search_kwargs={"k": len(by_hand)}))
            result[way] = [d.page_content for d in retriever.invoke(q["question"])]
        unchanged += len(result["defaults"]) == len(by_hand)
        sentences_above = run.chunks(f"sentences ≥ {t}", no)
        for name, cs in zip(names, (by_hand, result["defaults"], result["threshold"],
                                    whole_above(run, no, threshold), sentences_above)):
            chunks[name].append((A.gold_no(cs, q["evidence"]) is not None,
                                 sum(U.tokens_of_text(c) for c in cs)))
    values = {name: (sum(e for e, _ in xs), sum(t for _, t in xs) / len(xs))
              for name, xs in chunks.items()}
    return filter_lines(values, unchanged, len(run.questions))


# ---------- extractor ----------
def extractor_lines(question: str, line: int, extracts: list[str], chunks: int,
                    seconds: float, evidence: bool) -> list[str]:
    lines = [textwrap.shorten(f"Line {line}: {question}", 86, placeholder=" …"),
             (f"{chunks} chunks, {chunks} calls (one per chunk), {seconds:.1f} s; "
              f"our selection: one call"),
             (f"kept {len(extracts)}, dropped as NO_OUTPUT {chunks - len(extracts)}; "
              f"evidence in the extract: {'yes' if evidence else 'no'}")]
    lines += [textwrap.shorten(f"\"{' '.join(e.split())}\"", 86, placeholder=" …")
              for e in extracts[:4]]
    lines.append("\"Nothing found\" only if the answer is exactly NO_OUTPUT.")
    return lines


def command_extractor(run, line=A.EXAMPLE_LINE, llm=None) -> list[str]:
    """LLMChainExtractor on the chunks of "best first" for one question. llm: otherwise
    the language model from LLM_* (chat())."""
    from langchain_classic.retrievers.document_compressors import LLMChainExtractor
    from langchain_core.documents import Document

    q = run.questions[line - 1]
    chunks = run.chunks("best first", line)
    extractor = LLMChainExtractor.from_llm(llm or chat())
    start = time.perf_counter()
    extracts = [d.page_content for d in extractor.compress_documents(
        [Document(page_content=t) for t in chunks], q["question"])]
    seconds = time.perf_counter() - start
    evidence = A.gold_no(extracts, q["evidence"]) is not None
    return extractor_lines(q["question"], line, extracts, len(chunks), seconds, evidence)


# ---------- optimizer ----------
def punkt_sentences(text: str) -> list[str]:
    """The sentence splitter that SentenceEmbeddingOptimizer takes without tokenizer_fn:
    Punkt from NLTK, without a language model."""
    from llama_index.core.utils import globals_helper

    return globals_helper.punkt_tokenizer.tokenize(text)


def example_sentence(texts: dict) -> str:
    """The first sentence in the collection with "etc." in the middle, not a heading and
    not too long."""
    return next(s for t in texts.values() for s in A.sentences(t)
                if " etc. " in s and not A.U.is_heading(s) and 60 <= len(s) <= 200)


def optimizer_lines(sentence: str, pieces: list[str], sentences_49: int,
                    lengths: dict) -> list[str]:
    lines = [textwrap.shorten(f"Example: \"{sentence}\"", 86, placeholder=" …"),
             (f"Splitter of SentenceEmbeddingOptimizer: {len(pieces)} pieces, "
              f"sentences from 4.9: {sentences_49}")]
    lines += [textwrap.shorten(f"  {i}: \"{p}\"", 86, placeholder=" …")
              for i, p in enumerate(pieces[:3], 1)]
    lines += [f"{name:<38}{n:>8} characters" for name, n in lengths.items()]
    return lines


def command_optimizer(line=A.EXAMPLE_LINE, threshold=THRESHOLD, model=None) -> list[str]:
    """The sentence splitter on a sentence of a law, then the optimizer on the evidence
    chunk of one question: without a limit and with threshold_cutoff. model: otherwise
    bge-m3 through LlamaIndex."""
    from llama_index.core.postprocessor import SentenceEmbeddingOptimizer
    from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

    if model is None:
        from huggingface_hub.constants import HF_HUB_CACHE
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        model = HuggingFaceEmbedding(model_name=MODEL, cache_folder=HF_HUB_CACHE)
    texts, questions = U.read_laws(), A.test_set()
    sentence = example_sentence(texts)
    q = questions[line - 1]
    every = [A.chunk(p) for ps in U.structure(texts).parts.values() for p in ps]
    gold = every[A.gold_no(every, q["evidence"]) - 1]
    lengths = {f"evidence chunk for line {line}": A.number(len(gold))}
    for name, limit in (("  without a limit (defaults)", None),
                        (f"  threshold_cutoff {threshold:.2f}", threshold)):
        optimizer = SentenceEmbeddingOptimizer(embed_model=model, threshold_cutoff=limit)
        nodes = [NodeWithScore(node=TextNode(text=gold), score=1.0)]
        try:
            result = optimizer.postprocess_nodes(nodes, QueryBundle(q["question"]))
            lengths[name] = A.number(len(result[0].node.text))
        except ValueError:  # no sentence above the threshold
            lengths[name] = "0"
    return optimizer_lines(sentence, punkt_sentences(sentence), len(A.sentences(sentence)),
                           lengths)


def main():
    a = sys.argv[1:]
    if a == ["reorder"]:
        print("\n".join(command_reorder()))
    elif a == ["filter"]:
        print("\n".join(command_filter(A.Run())))
    elif a == ["extractor"]:
        print("\n".join(command_extractor(A.Run())))
    elif a == ["optimizer"]:
        print("\n".join(command_optimizer()))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
