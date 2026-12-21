"""The same ways with the tools from practice, measured the same way (optional).

    uv sync --extra frameworks
    uv run python with_frameworks.py
"""
from chunking import fixed, flat, header_line, tokenizer
from measure import HEAD, Measurement, row, verdict_line


def fixed_tool(size: int):
    """Fixed size in tokens; loads the model for it and takes its tokenizer."""
    from langchain_text_splitters import SentenceTransformersTokenTextSplitter

    splitter = SentenceTransformersTokenTextSplitter(
        model_name="BAAI/bge-m3", tokens_per_chunk=size, chunk_overlap=0)
    return splitter.split_text


def recursive_tool(size: int):
    """Paragraphs, lines, words; the size is counted by the tokenizer of bge-m3."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer(), chunk_size=size, chunk_overlap=0)
    return splitter.split_text


def structure_tool(size: int):
    """Split at the headings first; they end up in the metadata. From them we build the
    header line as in chunking.py; the recursive splitter splits long provisions."""
    from langchain_text_splitters import MarkdownHeaderTextSplitter

    headings = MarkdownHeaderTextSplitter(
        [("#", "law"), ("##", "part"), ("###", "provision")])
    rest = recursive_tool(size)

    def split(text: str) -> list[str]:
        chunks = []
        for piece in headings.split_text(text):
            meta = piece.metadata  # for example {"law": "The Working Time … (WTR)", …}
            if "provision" not in meta:
                continue  # only headings, no provision yet
            line = header_line(f"# {meta['law']}", meta.get("part", ""), meta["provision"])
            chunks += [f"{line}\n{c}" for c in rest(piece.page_content)]
        return chunks

    return split


def semantic_tool(percentile: int):
    """LlamaIndex: cut at the largest distances between neighbouring sentences, without a
    maximum size."""
    from huggingface_hub.constants import HF_HUB_CACHE
    from llama_index.core import Document
    from llama_index.core.node_parser import SemanticSplitterNodeParser
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    model = HuggingFaceEmbedding(model_name="BAAI/bge-m3", cache_folder=HF_HUB_CACHE)
    splitter = SemanticSplitterNodeParser(embed_model=model, buffer_size=1,
                                          breakpoint_percentile_threshold=percentile)
    return lambda text: [node.text for node in
                         splitter.get_nodes_from_documents([Document(text=text)])]


def compare_fixed(tool: list[str], own: list[str]) -> str:
    """The tool turns tokens back into text; line breaks get lost on the way."""
    if tool == own:
        return "exactly the same chunks"
    if len(tool) != len(own):
        return f"other chunks ({len(tool)} instead of {len(own)})"
    same = sum(flat(a) == flat(b) for a, b in zip(tool, own))
    text = f"{same} of {len(own)} chunks the same"
    if not any("\n" in c for c in tool) and any("\n" in c for c in own):
        text += ", without line breaks"
    return text


TOOLS = {
    "LangChain fixed 512": lambda: fixed_tool(512),
    "LangChain recursive 512": lambda: recursive_tool(512),
    "LangChain structure 512": lambda: structure_tool(512),
    "LlamaIndex semantic p95": lambda: semantic_tool(95),
}


def main():
    m = Measurement()
    splitters = {name: build() for name, build in TOOLS.items()}
    lines = [HEAD] + [row(m.measure(name, splitter=s)) for name, s in splitters.items()]
    tool = [c for t in m.texts.values() for c in splitters["LangChain fixed 512"](t)]
    own = [c for t in m.texts.values() for c in fixed(t, 512)]
    lines.append(f"LangChain fixed 512 vs fixed 512: {compare_fixed(tool, own)}")
    for name in ("recursive 512", "structure 512"):
        own, tool = m.measure(name), m.measure(f"LangChain {name}")
        lines.append(verdict_line("", own, tool, "MRR"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
