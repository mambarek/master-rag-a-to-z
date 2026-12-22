"""The web API from 6.3. New in 8.1: a history in the request, search with the graph.

Start: uv run uvicorn api:app --port 8080
"""
import copy
import json
import os
import secrets
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.security import APIKeyHeader
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field
from pydantic_core import from_json

from assistant import NOT_THERE, ROLES, RULES, Answer, Assistant, numbered, supported
from conversation import LENGTH, MESSAGES, Message, standalone
from graph import build_graph, find_in_graph
from hybrid import Search
from tracing import Trace

assistants = {}  # role -> Assistant, filled at startup
graphs = {}  # New in 8.1: role -> graph from 7.4 with the assistant of this role


@asynccontextmanager
async def lifespan(app):
    """Runs once at startup: the models are loaded, not with every question."""
    load_dotenv()
    names = [f"API_KEY_{r.upper()}" for r in ROLES]  # API_KEY_EVERYONE, API_KEY_HR
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise SystemExit(f"Missing in .env: {', '.join(missing)}")
    base = Assistant()
    for role, allowed in ROLES.items():
        assistant = copy.copy(base)  # its own search, the same models
        assistant.search = Search(base.search.client, base.search.model, allowed)
        assistants[role] = assistant
        graphs[role] = build_graph(assistant)  # searches with the search of this role
    yield


app = FastAPI(title="Northwind assistant", lifespan=lifespan)
key_header = APIKeyHeader(name="X-API-Key")


def role_from(key: str = Depends(key_header)):
    """The server determines the role from the key, not the user."""
    for role in ROLES:
        if secrets.compare_digest(key, os.environ[f"API_KEY_{role.upper()}"]):
            return role
    raise HTTPException(status_code=401, detail="Unknown key")


def trace_of_request(response: Response):
    """Every request gets a trace. Its ID goes back to the caller in the header."""
    trace = Trace()
    response.headers["X-Trace-Id"] = trace.id
    try:
        yield trace  # here the endpoint runs, for /stream up to the last event
    finally:
        trace.save()  # even if an error happens on the way


class Request(BaseModel):
    question: str = Field(min_length=1, max_length=LENGTH)  # new in 8.1: not empty
    # New in 8.1: the history comes from the client, at most the last six messages
    history: list[Message] = Field(default=[], max_length=MESSAGES)


class Result(BaseModel):
    question: str  # New in 8.1: how the server understood the message
    answer: str
    evidence: list[str]
    sources: list[str]


def understood(request, role, trace):
    """New in 8.1: the standalone question. The history goes into the trace only as a number."""
    trace.data.update(message=request.question, role=role, history=len(request.history))
    question = standalone(assistants[role], request.question, request.history, trace)
    trace.data["question"] = question
    return question


def find_chunks(question, role, trace):
    """New in 8.1: search as in 7.4, with the graph of the role."""
    chunks, way = find_in_graph(graphs[role], question, trace)
    trace.data["way"] = way
    return chunks


@app.post("/answer")
def answer(request: Request, role: str = Depends(role_from),
           trace: Trace = Depends(trace_of_request)) -> Result:
    """As in assistant.py: everything at once, when it is finished."""
    question = understood(request, role, trace)
    chunks = find_chunks(question, role, trace)
    text, a = assistants[role].decide(question, numbered(chunks), trace)
    trace.data["answer"] = text
    return Result(question=question, answer=text,
                  evidence=a.evidence if text != NOT_THERE else [],
                  sources=[c.provenance for c in chunks])


def stream(assistant, question, sources):
    """As ask_model in assistant.py, but with stream=True: the growing text."""
    schema = {"name": "answer", "schema": Answer.model_json_schema()}
    with assistant.client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": RULES},
                  {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {question}"}],
        temperature=0,
        response_format={"type": "json_schema", "json_schema": schema},
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
        stream=True,
    ) as pieces:
        text = ""
        for piece in pieces:
            if piece.choices and piece.choices[0].delta.content:
                text += piece.choices[0].delta.content
                yield text


@app.post("/stream", response_class=EventSourceResponse)
def stream_answer(request: Request, role: str = Depends(role_from),
                  trace: Trace = Depends(trace_of_request)):
    """First the question as understood, then the sources, then the checked answer."""
    question = understood(request, role, trace)
    yield ServerSentEvent(event="question", data=question)  # new in 8.1, before the search
    chunks = find_chunks(question, role, trace)
    yield ServerSentEvent(event="sources", data=[c.provenance for c in chunks])
    sources = numbered(chunks)
    shown, part = None, {}  # None means: not checked yet
    with trace.span("model") as data:  # model and check run into each other here
        for text in stream(assistants[role], question, sources):
            part = from_json(text, allow_partial="trailing-strings")
            if "answer" not in part:
                continue  # evidence and in_handbook are not finished yet
            if shown is None:  # check exactly once, before the first word goes out
                if not (part.get("in_handbook") and supported(part.get("evidence"), sources)):
                    break
                shown = ""
            new = part["answer"][len(shown):]
            if new:
                yield ServerSentEvent(event="text", data=new)
                shown += new
        data.update(in_handbook=part.get("in_handbook"), evidence=part.get("evidence"))
    trace.data["answer"] = NOT_THERE if shown is None else shown
    if shown is None:  # not supported: when in doubt, not there, as in 5.1
        yield ServerSentEvent(event="text", data=NOT_THERE)
    else:
        yield ServerSentEvent(event="evidence", data=part["evidence"])
