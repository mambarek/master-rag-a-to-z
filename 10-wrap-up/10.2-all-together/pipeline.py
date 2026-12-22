"""New in 10.2: one request from the message to the answer, with every stage that won in the
course. The API and the measurement use the same pipeline.

The order: understand the message (8.1), look into the answer cache (6.5), search and grade
with CRAG (7.4), answer or ask the tables (8.2). After the answer: detect and perhaps save
(6.6). The rules where the stages meet:
- The cache key is the standalone question, never the raw message.
- If the rewrite went wrong, there is no lookup and no saving.
- Only answers from the handbook go into the cache; table values change.
- No employee ID in the cache, not in the message or the question either.
- Answers from the HR tables are in the trace only as a length.
- The state of the cache: if anything an answer depends on changes, no entry is valid.
"""
import copy
from dataclasses import dataclass

import router
from assistant import NOT_THERE, ROLES, Assistant, numbered
from cache import AnswerCache, fingerprint, state_of
from conversation import REWRITE, standalone
from crag import LOOSE, REPHRASE, STRICT
from graph import MAX_SEARCHES, build_graph, find_in_graph
from hybrid import Search
from rerank import CANDIDATES
from router import Outcome, table_route
from tracing import EMPLOYEE_ID

COLLECTION = "answer_cache_all"  # a collection of its own, never the one from 6.5 to 6.7
LENGTH_ONLY = "<{} characters from the tables>"


def full_state(assistant):
    """The state from 6.6, plus everything an answer depends on in the whole pipeline."""
    return fingerprint(state_of(assistant), REWRITE, STRICT, LOOSE, REPHRASE,
                       MAX_SEARCHES, CANDIDATES, router.HEAD, router.WAYS)[:16]


def pairs(with_cache, collection=COLLECTION):
    """Per role an assistant with its own search and a graph, as in 8.2; with cache also
    an answer cache with the state of the whole pipeline."""
    base = Assistant()
    per_role = {}
    for role, allowed in ROLES.items():
        assistant = copy.copy(base)
        assistant.search = Search(base.search.client, base.search.model, allowed)
        if with_cache:
            assistant.cache = AnswerCache(assistant, collection)
            assistant.cache.state = full_state(assistant)
        per_role[role] = (assistant, build_graph(assistant))
    return per_role


def understood(assistant, message, history, trace):
    """The standalone question as in 8.1; plus whether the rewrite was valid."""
    trace.data.update(message=message, history=len(history))  # the history only as a number
    question = standalone(assistant, message, history, trace)
    trace.data["question"] = question
    valid = not any(s["name"] == "rewrite" and s["data"].get("invalid")
                    for s in trace.spans)
    return question, valid


@dataclass
class Turn:
    outcome: Outcome
    chunks: list | None  # the chunks in the prompt; None for a hit in the cache
    block: str | None    # why the answer must not go into the cache, otherwise None


def handbook_or_tables(assistant, graph, question, role, trace):
    """As reply in router.py (8.2), and also returns the chunks of the handbook search."""
    chunks, way = find_in_graph(graph, question, trace)
    trace.data["way"] = way
    text, a = assistant.decide(question, numbered(chunks), trace)
    if text != NOT_THERE:
        trace.data["route"] = "handbook"
        sources = [c.provenance for c in chunks]
        return Outcome("handbook", text, sources, evidence=a.evidence), chunks
    return table_route(assistant, question, role, trace), chunks


def for_trace(outcome, role):
    """What goes into the trace: the text, from the HR tables only its length."""
    if role == "hr" and outcome.route == "evaluate":
        return LENGTH_ONLY.format(len(outcome.text))
    return outcome.text


def block_from(valid, outcome):
    """Why an answer must not go into the cache, otherwise None."""
    if not valid:
        return "not rewritten"
    if outcome.route != "handbook":
        return f"route {outcome.route}"  # table values change
    return None


def respond(pair, message, history, role, trace):
    """One request up to the answer. What comes after it is done by afterwards."""
    assistant, graph = pair
    trace.data["role"] = role
    question, valid = understood(assistant, message, history, trace)
    entry = assistant.from_cache(question, trace) if valid else None
    if entry:
        trace.data["route"] = "handbook"
        outcome = Outcome("handbook", entry["answer"], entry["sources"],
                          evidence=entry["evidence"])
        turn = Turn(outcome, None, None)
    else:
        outcome, chunks = handbook_or_tables(assistant, graph, question, role, trace)
        turn = Turn(outcome, chunks, block_from(valid, outcome))
    trace.data["answer"] = for_trace(outcome, role)
    return turn


def with_employee_id(*texts):
    """Is there an employee ID in one of the texts? The detector from 6.6 does not know this
    way of writing it."""
    return any(EMPLOYEE_ID.search(t or "") for t in texts)


def afterwards(assistant, turn, trace, block=None):
    """After the answer: detect in message and question, then perhaps save.
    block comes from outside, such as "incomplete" for the stream. An employee ID in the
    message, question or answer blocks too (as in the trace: never an employee ID)."""
    o = turn.outcome
    number = with_employee_id(trace.data.get("message"), trace.data["question"], o.text)
    block = block or turn.block or ("employee ID" if number else None)
    return assistant.remember(trace.data["question"], o.text, o.evidence, turn.chunks, trace,
                              message=trace.data.get("message"), block=block)
