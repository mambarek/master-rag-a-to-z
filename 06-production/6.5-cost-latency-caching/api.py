"""The web API from 6.3. New in 6.5: an answer cache per role, also for /stream.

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
from pydantic import BaseModel, ValidationError
from pydantic_core import from_json

from assistant import NOT_THERE, ROLES, RULES, Answer, Assistant, numbered, supported
from cache import AnswerCache, old_entries
from hybrid import Search
from tracing import Trace

assistants = {}  # role -> Assistant, filled at startup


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
        assistant.cache = AnswerCache(assistant)  # New in 6.5: its own state per role
        assistants[role] = assistant
    states = {a.cache.state for a in assistants.values()}
    gone = assistant.cache.clean_up(states)  # delete other states and what has expired
    print(f"Answer cache: {old_entries(gone)} deleted")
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
    question: str


class Result(BaseModel):
    answer: str
    evidence: list[str]
    sources: list[str]


@app.post("/answer")
def answer(request: Request, role: str = Depends(role_from),
           trace: Trace = Depends(trace_of_request)) -> Result:
    """As in assistant.py: everything at once, when it is finished. New in 6.5: with cache."""
    assistant = assistants[role]
    trace.data.update(question=request.question, role=role)
    text, evidence, sources = assistant.respond(request.question, trace)
    trace.data["answer"] = text
    return Result(answer=text, evidence=evidence, sources=sources)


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


def complete(text):
    """New in 6.5: did the stream reach its end? Only then does the answer go into the cache."""
    try:
        Answer.model_validate_json(text)
    except ValidationError:
        return False
    return True


@app.post("/stream", response_class=EventSourceResponse)
def stream_answer(request: Request, role: str = Depends(role_from),
                  trace: Trace = Depends(trace_of_request)):
    """Sources at once, then the answer piece by piece, but only after the check."""
    assistant = assistants[role]
    trace.data.update(question=request.question, role=role)
    entry = assistant.from_cache(request.question, trace)
    if entry:  # New in 6.5: a hit comes all at once, there is nothing to wait for
        trace.data["answer"] = entry["answer"]
        yield ServerSentEvent(event="sources", data=entry["sources"])
        yield ServerSentEvent(event="text", data=entry["answer"])
        yield ServerSentEvent(event="evidence", data=entry["evidence"])
        return
    chunks = assistant.find(request.question, trace)
    provenance = [c.provenance for c in chunks]
    yield ServerSentEvent(event="sources", data=provenance)
    sources = numbered(chunks)
    shown, part = None, {}  # None means: not checked yet
    with trace.span("model") as data:  # model and check run into each other here
        for text in stream(assistant, request.question, sources):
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
        if assistant.cache is not None and complete(text):  # New in 6.5: only whole answers
            assistant.cache.save(request.question, shown, part["evidence"], provenance)
        yield ServerSentEvent(event="evidence", data=part["evidence"])
