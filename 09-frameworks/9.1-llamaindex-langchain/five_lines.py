"""New in 9.1: RAG in five lines, as at the start of the docs, with LlamaIndex and its
defaults. Changed is only what is needed without a cloud: our model and bge-m3."""
import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub.constants import HF_HUB_CACHE
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike

from recorder import Recorder, line

HANDBOOK = Path(__file__).parents[2] / "handbook"
QUESTIONS = ["When are core hours?", "How long is the probation period?",
             "Which supplier should I order from?"]


def configure(http_client=None):
    """Our model instead of the cloud, bge-m3 instead of the default embedding.
    Nothing else."""
    load_dotenv()
    Settings.llm = OpenAILike(model=os.environ["LLM_MODEL"],
                              api_base=os.environ["LLM_BASE_URL"],
                              api_key=os.environ.get("LLM_API_KEY", "local"),
                              http_client=http_client)
    # cache_folder: otherwise LlamaIndex loads bge-m3 again into a folder of its own
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3",
                                                cache_folder=HF_HUB_CACHE)


def build(folder=HANDBOOK):
    """The lines from the docs. Back come the index, to look inside, and the query
    engine."""
    documents = SimpleDirectoryReader(folder).load_data()
    index = VectorStoreIndex.from_documents(documents)
    return index, index.as_query_engine(similarity_top_k=3)


def answer(qe, question):
    """The fifth line: ask. Plus the files that the chunks in the prompt came from."""
    response = qe.query(question)
    return str(response), [n.node.metadata["file_name"] for n in response.source_nodes]


def look_inside(index, qe):
    """What the five lines have quietly decided."""
    print(f"Chunks in the index: {len(index.docstore.docs)}")
    template = qe.get_prompts()["response_synthesizer:text_qa_template"]
    print(f"Prompt template:\n{template.get_template()}")
    llm = Settings.llm
    print(f"Model: is_chat_model {llm.is_chat_model}, temperature {llm.temperature}, "
          f"context_window {llm.context_window}\n")


def main():
    p = argparse.ArgumentParser(description="RAG in five lines with LlamaIndex")
    p.add_argument("questions", nargs="*", default=QUESTIONS)
    p.add_argument("--look-inside", action="store_true",
                   help="show chunks, prompt, settings and requests")
    args = p.parse_args()
    recorder = Recorder()
    configure(recorder.client())
    index, qe = build()
    if args.look_inside:
        look_inside(index, qe)
    for question in args.questions:
        text, files = answer(qe, question)
        print(f"Question: {question}\nAnswer: {text}\nSources: {', '.join(files)}")
        for entry in recorder.collect() if args.look_inside else []:
            print(f"  {line(entry)}")
        print()


if __name__ == "__main__":
    main()
