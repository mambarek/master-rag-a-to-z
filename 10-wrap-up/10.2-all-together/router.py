"""New in 8.2: first the handbook, as in 8.1. Only if it does not answer the question does a
router decide: search courses, evaluate the tables or no answer."""
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from assistant import NOT_THERE, numbered
from courses import find_courses, source
from crag import ask_for
from database import TABLES
from graph import find_in_graph
from query import evaluate, for_client

# What the model learns about each table; which ones it sees depends on the role
DESCRIPTION = {
    "courses": "the course catalogue (title, topic, location, start date, days, price, "
               "description)",
    "leave_accounts": ("the leave accounts of the employees "
                       "(team, location, entitlement, days taken)"),
}
HEAD = """The handbook of Northwind Ltd did not answer the question. \
Decide whether the tables help. \
search shows a few courses that fit the wish; evaluate runs a database query over all entries."""
WAYS = """source: search, if someone looks for a suitable training course to attend, for example \
on a topic, at a place or at a time, and wants a few courses suggested.
evaluate, if the answer is calculated from the entries of the tables: how many, in total, on \
average, the most or the fewest, the cheapest or the most expensive, or one value of a named \
entry such as its price, date or location.
none, if the answer cannot be in these tables."""


class Route(BaseModel):
    source: Literal["search", "evaluate", "none"]


@dataclass
class Outcome:
    route: str  # handbook, search, evaluate or none
    text: str
    sources: list[str]
    query: dict | None = None  # what the client sees of the query
    courses: list[int] = field(default_factory=list)  # ids of the courses shown
    evidence: list[str] = field(default_factory=list)  # only for the handbook


def router_prompt(role):
    """The router only names the tables the role may read."""
    parts = [DESCRIPTION[t] for t in TABLES[role]]
    if len(parts) == 1:
        tables = f"There is one table: {parts[0]}."
    else:
        tables = f"There are two tables: {parts[0]} and {parts[1]}."
    return f"{HEAD}\n{tables}\n{WAYS}"


def choose_route(assistant, question, role, trace):
    with trace.span("router") as s:
        route = ask_for(assistant.client, router_prompt(role), f"Question: {question}", Route)
        s["source"] = route.source if route else "none"  # when in doubt, none
        s["invalid"] = route is None
    return s["source"]


def table_route(assistant, question, role, trace, route=None, with_filter=True):
    """The way behind the handbook. route replaces the router (for the measurement)."""
    route = route or choose_route(assistant, question, role, trace)
    trace.data["route"] = route
    if route == "search":
        text, courses = find_courses(assistant, question, trace, with_filter)
        return Outcome("search", text, [source(c) for c in courses],
                       courses=[c["id"] for c in courses])
    if route == "evaluate":
        evaluated = evaluate(assistant, question, role, trace)
        return Outcome("evaluate", evaluated.text, [], query=for_client(evaluated))
    return Outcome("none", NOT_THERE, [])


def reply(assistant, graph, question, role, trace, route=None, with_filter=True):
    """As /answer in 8.1: the handbook with the graph. Not supported: the table route."""
    chunks, way = find_in_graph(graph, question, trace)
    trace.data["way"] = way
    text, a = assistant.decide(question, numbered(chunks), trace)
    if text != NOT_THERE:
        trace.data["route"] = "handbook"
        result = Outcome("handbook", text, [c.provenance for c in chunks], evidence=a.evidence)
    else:
        result = table_route(assistant, question, role, trace, route, with_filter)
    trace.data["answer"] = result.text
    return result
