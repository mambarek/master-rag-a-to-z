"""New in 7.5: a router up front and searching in several steps (multi-hop), as a graph."""
import argparse
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from assistant import NOT_THERE, ROLES, numbered
from crag import ask_for, report
from graph import build_graph as build_crag
from graph import draw, find_in_graph
from tracing import Trace

MAX_STEPS = 3  # at most three searches; after the third there is no more follow-up
HINT = "I answer questions about the handbook of Northwind Ltd."
EXAMPLE = "I clicked a link in a suspicious email. Which number do I call?"

# As in 7.4 every character counts, every line break too. A \ at the end of a line continues
# the line in the code, without a line break in the text.
CLASSIFY = """You sort messages to the assistant for the handbook of Northwind Ltd.
way: "simple" for a question about exactly one thing, "multi_step" for a question with \
several parts,
"none" only for greetings, thanks and requests with no connection to work, such as poems, \
the weather or maths problems."""

FOLLOW_UP = """You help to answer a question about the handbook of Northwind Ltd in full.
You get the question and the partial answers that have already been found.
follow_up_question: What still has to be looked up in the handbook so that the question \
is fully answered?
One short question about exactly one missing thing. Do not ask about things the question \
does not ask about,
and do not assume anything that is not in the partial answers. If everything is already \
answered, it stays empty."""


class Classification(BaseModel):
    # New in 7.5: Literal allows only these three values, Pydantic turns them into an enum
    way: Literal["simple", "multi_step", "none"]


class Progress(BaseModel):
    follow_up_question: str  # empty means: everything is answered


def choose_way(assistant, question, trace=None):
    """The router: simple, multi_step or none. No JSON gives simple, so we search."""
    trace = trace or Trace()
    with trace.span("classify") as data:
        c = ask_for(assistant.client, CLASSIFY, question, Classification)
        way = c.way if c else "simple"
        data.update(way=way, invalid=c is None)
    report(f"router: {way}")
    return way


def ask_follow_up(assistant, question, answers, trace=None):
    """What is still missing? A follow-up question or empty. No JSON gives empty, so done."""
    so_far = "\n".join(f"- {t}" for t in answers) or "- (none yet)"
    trace = trace or Trace()
    with trace.span("follow_up") as data:
        p = ask_for(assistant.client, FOLLOW_UP,
                    f"Question: {question}\n\nPartial answers:\n{so_far}", Progress)
        follow_up_question = p.follow_up_question.strip() if p else ""
        data.update(follow_up_question=follow_up_question, invalid=p is None)
    report(f"follow-up: {follow_up_question}" if follow_up_question else "follow-up: done")
    return follow_up_question


class State(TypedDict):
    question: str
    way: str  # simple, multi_step or none
    step_question: str  # what the next step searches for; empty: no more steps
    asked: list  # all questions that have already been searched for
    chunks: list  # all chunks of all steps, in the order of their numbers
    answers: list  # the partial answers
    steps: list  # per step the question and the text from decide
    trace: Trace | None


def by_way(s):
    """The edge of the router: which node belongs to the way."""
    return {"none": "none", "simple": "once", "multi_step": "step"}[s["way"]]


def after_step(s):
    """After the third step we stop, otherwise we ask what is still missing."""
    return END if len(s["steps"]) >= MAX_STEPS else "follow_up"


def after_follow_up(s):
    """A new follow-up question: one more step. Otherwise done."""
    return "step" if s["step_question"] else END


def build_graph(assistant, router=True):
    """Without a router the graph starts on the way that is in the initial state."""
    crag = build_crag(assistant)  # the graph from 7.4, built once, for every step

    def classify(s):
        return {"way": choose_way(assistant, s["question"], s["trace"])}

    def none(s):
        return {"way": "none"}  # no search, no model call

    def once(s):
        chunks, _ = find_in_graph(crag, s["question"], s["trace"])  # exactly as in 7.4
        text, _ = assistant.decide(s["question"], numbered(chunks), s["trace"])
        return {"chunks": chunks, "steps": [(s["question"], text)],
                "answers": [text] if text and text != NOT_THERE else []}

    def step(s):
        question, trace = s["step_question"], s["trace"] or Trace()
        report(f"step {len(s['steps']) + 1}: {question}")
        with trace.span("step") as data:
            data["question"] = question
            new, _ = find_in_graph(crag, question, trace)
            # new chunks at the back, so the old ones keep their numbers [1], [2] ...
            chunks = s["chunks"] + [c for c in new if c not in s["chunks"]]
            text, _ = assistant.decide(question, numbered(chunks), trace)
        answers = s["answers"]
        if text and text != NOT_THERE and text not in answers:
            answers = answers + [text]
        return {"chunks": chunks, "answers": answers,
                "steps": s["steps"] + [(question, text)]}

    def follow_up(s):
        question = ask_follow_up(assistant, s["question"], s["answers"], s["trace"])
        if question in s["asked"]:
            return {"step_question": ""}  # asked already: done
        return {"step_question": question, "asked": s["asked"] + [question]}

    g = StateGraph(State)
    for name, node in (("none", none), ("once", once), ("step", step),
                       ("follow_up", follow_up)):
        g.add_node(name, node)
    targets = ["none", "once", "step"]
    if router:
        g.add_node("classify", classify)
        g.add_edge(START, "classify")
        g.add_conditional_edges("classify", by_way, targets)
    else:  # New in 7.5: a conditional edge right from START, the way is in the state
        g.add_conditional_edges(START, by_way, targets)
    g.add_edge("none", END)
    g.add_edge("once", END)
    g.add_conditional_edges("step", after_step, ["follow_up", END])
    g.add_conditional_edges("follow_up", after_follow_up, ["step", END])
    return g.compile()


def answer(graph, question, trace=None, way=""):
    """Text, chunks and what happened on the way. Without a router, way sets the way."""
    s = graph.invoke({"question": question, "way": way, "step_question": question,
                      "asked": [question], "chunks": [], "answers": [], "steps": [],
                      "trace": trace})
    if s["way"] == "none":
        text = HINT
    else:
        text = " ".join(s["answers"]) or NOT_THERE
    info = {"way": s["way"], "steps": s["steps"], "partial_answers": len(s["answers"])}
    return text, s["chunks"], info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--way", choices=["simple", "multi_step"], help="without the router")
    parser.add_argument("--role", choices=ROLES, default="everyone")
    parser.add_argument("--mermaid", action="store_true", help="only show the graph")
    args = parser.parse_args()
    if args.mermaid:
        print(draw(build_graph(None, router=not args.way)))  # without models
        return
    from assistant import Assistant

    question = " ".join(args.question) or EXAMPLE
    assistant = Assistant(args.role)
    graph = build_graph(assistant, router=not args.way)
    text, chunks, info = answer(graph, question, way=args.way or "")
    print(f"Answer: {text}")
    for n, c in enumerate(chunks, 1):
        print(f"[{n}] {c.provenance}")
    print(f"Way: {info['way']}, steps: {len(info['steps'])}")


if __name__ == "__main__":
    main()
