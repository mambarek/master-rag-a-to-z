"""New in 7.5: search without an index. An agent searches words, reads sections at runtime."""
import argparse
import json
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from openai import OpenAI

from assistant import K, NOT_THERE, ROLES, Assistant, numbered
from crag import report
from document import load_chunks
from tracing import Trace

MAX_CALLS = 8  # model calls of the agent, after that it ends without an error
LIMIT = "Model call limits exceeded"  # this is how the message of the middleware begins
EXAMPLE = "What do I need form F-17 for?"

# As in 7.4 every character counts, every line break too.
RULES = """You look for the sections in the handbook of Northwind Ltd that answer a question.
There is no search index. With search_words you find sections in which one of several \
words
occurs; word beginnings are enough, "park" finds parks and parking. If you find nothing, \
try
other words, the way a handbook would name the thing. Read the fitting sections with
read_section, at most three, before you are done. Then answer with: done"""


class WithoutIndex(Assistant):
    """decide from 6.3 as before, but without Qdrant, bge-m3 and the reranker."""

    def __init__(self, role="everyone"):  # replaces __init__ from 6.3: no index
        load_dotenv()
        self.client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                             api_key=os.environ.get("LLM_API_KEY", "local"))
        # permissions as in 5.2, quarantine as in 5.3: only what the role may read
        self.chunks = [c for c in load_chunks() if c.access in ROLES[role]]


def model():
    """The language model for the agent, as in 7.2."""
    return ChatOpenAI(model=os.environ["LLM_MODEL"], base_url=os.environ["LLM_BASE_URL"],
                      api_key=os.environ.get("LLM_API_KEY", "local"), temperature=0,
                      extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")))


def by_section(chunks):
    """Provenance -> its chunks. A section can consist of several chunks."""
    sections = {}
    for c in chunks:
        sections.setdefault(c.provenance, []).append(c)
    return sections


def tools(sections):
    """The two tools of the agent: search words like grep -i, read a section."""

    @tool
    def search_words(words: str) -> str:
        """Searches the handbook for words, separated by spaces, upper or lower case does not
        matter, word beginnings are enough. Returns sections, sorted by the number of words."""
        parts = [w.lower() for w in words.split() if len(w) > 2]
        count = {}
        for provenance, chunks in sections.items():
            # as grep in the file: the headings belong to it
            text = " ".join([provenance] + [c.text for c in chunks]).lower()
            count[provenance] = sum(w in text for w in parts)
        hits = sorted((p for p in count if count[p]), key=lambda p: -count[p])[:8]
        return "\n".join(f"{p} (words: {count[p]})" for p in hits) or "No hits."

    @tool
    def read_section(provenance: str) -> str:
        """Reads a whole section. provenance as in the hits,
        for example "Chapter › Section"."""
        chunks = sections.get(provenance.strip())
        if not chunks:
            return "This section does not exist."
        return "\n\n".join(c.text for c in chunks)

    return [search_words, read_section]


def read_from(sections, calls):
    """The chunks read, in the order of the calls, each once. We take them from the calls,
    because several calls in one answer run at the same time."""
    read = []
    for name, arguments in calls:
        if name == "read_section":
            for c in sections.get(str(arguments.get("provenance", "")).strip(), []):
                if c not in read:
                    read.append(c)
    return read


def find_without_index(assistant, question, trace=None):
    """The agent searches and reads. The first K chunks read go on as in 7.4."""
    trace = trace or Trace()
    sections = by_section(assistant.chunks)
    with trace.span("agent") as data:
        limit = ModelCallLimitMiddleware(run_limit=MAX_CALLS, exit_behavior="end")
        agent = create_agent(model(), tools(sections), system_prompt=RULES,
                             middleware=[limit])
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        replies = [m for m in result["messages"] if isinstance(m, AIMessage)]
        # If the limit applies, the middleware appends a message: that is no model call
        at_limit = bool(replies) and str(replies[-1].content).startswith(LIMIT)
        calls = [(c["name"], c["args"]) for m in replies for c in m.tool_calls]
        read = read_from(sections, calls)
        data.update(tools=calls, read=[c.provenance for c in read])
    for name, arguments in calls:
        report(f"{name}: {', '.join(map(str, arguments.values()))}")
    info = {"read": len(read), "calls": len(replies) - (1 if at_limit else 0),
            "limit": at_limit, "tools": calls}
    return read[:K], info


def answer(assistant, question, trace=None):
    """As with the other variants: text, chunks and what happened on the way."""
    chunks, info = find_without_index(assistant, question, trace)
    if not chunks:
        report("nothing read")
        return NOT_THERE, [], info  # without sources we do not ask the model
    text, _ = assistant.decide(question, numbered(chunks), trace)
    return text, chunks, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--role", choices=ROLES, default="everyone")
    args = parser.parse_args()
    question = " ".join(args.question) or EXAMPLE
    text, chunks, info = answer(WithoutIndex(args.role), question)
    print(f"Answer: {text}")
    for n, c in enumerate(chunks, 1):
        print(f"[{n}] {c.provenance}")
    print(f"Chunks read: {info['read']}, model calls of the agent: {info['calls']}")


if __name__ == "__main__":
    main()
