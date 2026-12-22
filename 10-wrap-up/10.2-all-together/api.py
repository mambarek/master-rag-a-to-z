"""The web API from 6.3, put together from 6.7 and 8.2.

New in 10.2: the order of a request is in pipeline.py, the same for /answer and the
measurement. Here is only what belongs to the API: keys, trace, notice, clean-up and the
stream that shows the answer while it is being written.

Start: uv run uvicorn api:app --port 8080
"""
import asyncio
import json
import os
import secrets
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Response
from fastapi.security import APIKeyHeader
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field, ValidationError
from pydantic_core import from_json

from assistant import ROLES, RULES, Answer, numbered, supported
from cache import EXPIRY, old_entries
from conversation import LENGTH, MESSAGES, Message
from courses import COLLECTION as COURSES
from database import connect
from graph import find_in_graph
from pipeline import Turn, afterwards, block_from, for_trace, pairs, respond, understood
from router import Outcome, table_route
from tracing import EXPIRY_DAYS, Trace, traces
from tracing import clean_up as clean_up_traces

per_role = {}  # role -> (assistant, graph), filled at startup
HOUR = 3600  # this often the API cleans up, in seconds (6.6)


def clean_up():
    """As in 6.6: expired entries and those under an old rule from the cache, traces after
    the expiry. New in 10.2: only in its own collection, with the states of the whole
    pipeline."""
    old_traces = clean_up_traces()
    states = {a.cache.state for a, _ in per_role.values()}
    cache = next(iter(per_role.values()))[0].cache  # one collection for all roles
    return cache.clean_up(states), old_traces


async def every_hour():
    """As in 6.6: calls clean_up every hour, in a thread: the API stays free."""
    while True:
        await asyncio.sleep(HOUR)
        try:
            await asyncio.to_thread(clean_up)
        except Exception as error:  # Qdrant briefly gone, for example: again in an hour
            print(f"Clean-up failed: {type(error).__name__}")


@asynccontextmanager
async def lifespan(app):
    """Runs once at startup: the models are loaded, not with every question."""
    load_dotenv()
    names = [f"API_KEY_{r.upper()}" for r in ROLES]  # API_KEY_EVERYONE, API_KEY_HR
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise SystemExit(f"Missing in .env: {', '.join(missing)}")
    connect().close()  # as in 8.2: if northwind.db is missing, the start stops with a hint
    per_role.update(pairs(with_cache=True))  # New in 10.2: assistant, graph and cache
    if not per_role["everyone"][0].search.client.collection_exists(COURSES):
        raise SystemExit(f"Collection {COURSES} is missing. "
                         "First: uv run python courses.py --create")
    gone, old_traces = clean_up()
    print(f"Answer cache: {old_entries(gone)} deleted")
    print(f"Traces: {traces(old_traces)} older than {EXPIRY_DAYS} days deleted")
    task = asyncio.create_task(every_hour())
    yield
    task.cancel()  # the API ends, and so does the loop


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
    question: str = Field(min_length=1, max_length=LENGTH)
    history: list[Message] = Field(default=[], max_length=MESSAGES)  # as in 8.1


class Result(BaseModel):
    question: str  # how the server understood the message (8.1)
    answer: str
    evidence: list[str]
    sources: list[str]
    route: str  # handbook, search, evaluate or none (8.2)
    query: dict | None


def notice():
    """What the users need to know, as in 6.6. New in 10.2: two sentences on the history
    and on the HR tables."""
    return "\n".join([
        "You are chatting with an AI assistant. Its answers can be wrong.",
        f"For troubleshooting, we keep questions and answers for {EXPIRY_DAYS} days. Names "
        "and other personal data are replaced automatically; this does not always work.",
        "Questions and answers without personal data and without sensitive topics are "
        f"reused for up to {EXPIRY // 3600} hours for everyone with your role and then "
        "deleted in the hourly clean-up.",
        "Your program sends the history of the conversation with every message; of it, we "
        "only keep how many messages there were.",
        "Answers from the HR tables are only kept as a length: not in plain text and not in "
        "the cache for others.",
        "You can find more in your company's privacy notice."])


@app.get("/notice")
def read_notice():
    """Without a key, so that every interface shows it before the first question (6.6)."""
    return {"notice": notice()}


@app.post("/answer")
def answer(request: Request, background: BackgroundTasks,
           role: str = Depends(role_from),
           trace: Trace = Depends(trace_of_request)) -> Result:
    """Everything at once, when it is finished. Detecting and saving run afterwards."""
    pair = per_role[role]
    turn = respond(pair, request.question, request.history, role, trace)
    trace.finish()
    background.add_task(afterwards, pair[0], turn, trace)
    o = turn.outcome
    return Result(question=trace.data["question"], answer=o.text, evidence=o.evidence,
                  sources=o.sources, route=o.route, query=o.query)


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
    """Did the stream reach its end? Only then may the answer go into the cache (6.5)."""
    try:
        Answer.model_validate_json(text)
    except ValidationError:
        return False
    return True


def text_piece(trace, text):
    """A piece of the answer. New in 10.2: with the first one, the trace notes the time."""
    trace.data.setdefault("first_word_ms", trace.ms())
    return ServerSentEvent(event="text", data=text)


@app.post("/stream", response_class=EventSourceResponse)
def stream_answer(request: Request, background: BackgroundTasks,
                  role: str = Depends(role_from),
                  trace: Trace = Depends(trace_of_request)):
    """First the question as understood. A hit comes all at once. Otherwise the sources only
    after the check, then the answer piece by piece; not supported: the tables (8.2).
    Detecting and saving are registered before the last event (6.6)."""
    assistant, graph = per_role[role]
    trace.data["role"] = role
    question, valid = understood(assistant, request.question, request.history, trace)
    yield ServerSentEvent(event="question", data=question)
    entry = assistant.from_cache(question, trace) if valid else None
    if entry:  # a hit comes all at once, there is nothing to wait for
        o = Outcome("handbook", entry["answer"], entry["sources"],
                    evidence=entry["evidence"])
        trace.data.update(route="handbook", answer=o.text)
        yield ServerSentEvent(event="sources", data=o.sources)
        yield text_piece(trace, o.text)
        trace.finish()
        background.add_task(afterwards, assistant, Turn(o, None, None), trace)
        yield ServerSentEvent(event="evidence", data=o.evidence)
        return
    chunks, way = find_in_graph(graph, question, trace)  # CRAG as in 7.4
    trace.data["way"] = way
    sources = numbered(chunks)
    shown, part, text = None, {}, ""  # None means: not checked yet
    with trace.span("model") as data:  # model and check run into each other here
        for text in stream(assistant, question, sources):
            part = from_json(text, allow_partial="trailing-strings")
            if not (part.get("answer") or "").strip():  # New in 10.2: never empty
                continue  # no word yet; before it come evidence and in_handbook
            if shown is None:  # check exactly once, before the first word goes out
                if not (part.get("in_handbook") and supported(part.get("evidence"), sources)):
                    break
                yield ServerSentEvent(event="sources", data=[c.provenance for c in chunks])
                shown = ""
            new = part["answer"][len(shown):]
            if new:
                yield text_piece(trace, new)
                shown += new
        data.update(in_handbook=part.get("in_handbook"), evidence=part.get("evidence"))
    if shown is not None:  # supported: from the handbook
        o = Outcome("handbook", shown, [c.provenance for c in chunks],
                    evidence=part["evidence"])
        trace.data.update(route="handbook", answer=shown)
        trace.finish()
        turn = Turn(o, chunks, block_from(valid, o))
        broken_off = None if complete(text) else "incomplete"  # only whole answers
        background.add_task(afterwards, assistant, turn, trace, broken_off)
        yield ServerSentEvent(event="evidence", data=o.evidence)
        return
    o = table_route(assistant, question, role, trace)  # not supported: the router from 8.2
    trace.data["answer"] = for_trace(o, role)
    if o.query:
        yield ServerSentEvent(event="query", data=o.query)
    yield ServerSentEvent(event="sources", data=o.sources)
    trace.finish()
    background.add_task(afterwards, assistant, Turn(o, chunks, block_from(valid, o)), trace)
    yield text_piece(trace, o.text)
