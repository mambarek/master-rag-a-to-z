"""New in 7.4: the same flow as in crag.py, as a graph with LangGraph."""
import argparse
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from assistant import K, NOT_THERE, ROLES, numbered
from crag import grade, rephrase, report
from rerank import CANDIDATES
from tracing import Trace

MAX_SEARCHES = 2  # the first search and at most one with the new question


class State(TypedDict):
    """What the nodes pass on to each other: a dictionary with fixed keys.

    No Pydantic, no check at runtime; the names help with reading.
    """
    question: str
    search_question: str  # empty until rephrased
    ranked: list  # the first ten of the last search
    first: list  # the first three of the first search, for the fallback
    chunks: list  # what goes to decide at the end
    way: str
    searches: int
    trace: Trace | None


def after_grade(s):
    """If one fits, we are done. Otherwise wider, after the second search fall back."""
    if s["chunks"]:
        return END
    return "wider" if s["searches"] < MAX_SEARCHES else "fallback"


def after_wider(s):
    """If one of the first ten fits, we are done. Otherwise rephrase the question."""
    return END if s["chunks"] else "rephrase"


def after_rephrase(s):
    """Search once more with the new question. If there is none, fall back."""
    return "search" if s["search_question"] else "fallback"


def build_graph(assistant):
    """Five nodes, three route functions. The nodes see the assistant."""

    def search(s):
        ranked = assistant.find(s["search_question"] or s["question"], s["trace"],
                                count=CANDIDATES)
        new = {"ranked": ranked, "searches": s["searches"] + 1}
        if s["searches"] == 0:
            new["first"] = ranked[:K]
        return new

    def grade_first(s):
        first = s["ranked"][:K]
        if grade(assistant, s["question"], first, strict=True, trace=s["trace"]):
            return {"chunks": first, "way": "first" if s["searches"] == 1 else "new"}
        return {"chunks": []}

    def wider(s):
        fitting = grade(assistant, s["question"], s["ranked"], strict=False, trace=s["trace"])
        if fitting:
            return {"chunks": [s["ranked"][n] for n in fitting], "way": "wider"}
        return {"chunks": []}

    def rephrase_question(s):
        return {"search_question": rephrase(assistant, s["question"], s["trace"]) or ""}

    def fallback(s):
        report("fallback: the first three hits")
        return {"chunks": s["first"], "way": "fallback"}

    g = StateGraph(State)
    g.add_node("search", search)
    g.add_node("grade", grade_first)
    g.add_node("wider", wider)
    g.add_node("rephrase", rephrase_question)
    g.add_node("fallback", fallback)
    g.add_edge(START, "search")
    g.add_edge("search", "grade")
    g.add_conditional_edges("grade", after_grade, ["wider", "fallback", END])
    g.add_conditional_edges("wider", after_wider, ["rephrase", END])
    g.add_conditional_edges("rephrase", after_rephrase, ["search", "fallback"])
    g.add_edge("fallback", END)
    return g.compile()


def find_in_graph(graph, question, trace=None):
    """As find_checked in crag.py: chunks and way."""
    s = graph.invoke({"question": question, "search_question": "", "searches": 0,
                      "chunks": [], "trace": trace})
    return s["chunks"], s["way"]


def draw(graph):
    """The graph as Mermaid text, without a web service."""
    return graph.get_graph().draw_mermaid()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--role", choices=ROLES, default="everyone")
    parser.add_argument("--mermaid", action="store_true", help="only show the graph")
    args = parser.parse_args()
    if args.mermaid:
        print(draw(build_graph(None)))  # without models
        return
    from assistant import Assistant

    question = " ".join(args.question) or "Is there a commuter benefit?"
    assistant = Assistant(args.role)
    chunks, way = find_in_graph(build_graph(assistant), question)
    text, a = assistant.decide(question, numbered(chunks))
    print(f"Answer:   {text}")
    if text != NOT_THERE:
        for e in a.evidence:
            print(f"Evidence: “{e}”")
    for n, c in enumerate(chunks, 1):
        print(f"[{n}] {c.provenance}")
    print(f"Way: {way}")


if __name__ == "__main__":
    main()
