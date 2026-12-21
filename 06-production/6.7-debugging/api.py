"""The web API from 6.3. New in 6.5: an answer cache per role, also for /stream.
New in 6.6: detecting personal data and filling the cache only after the answer (remember as
a background task), cleaning up every hour and a notice for the users under /notice.

Start: uv run uvicorn api:app --port 8080
"""
import asyncio
import copy
import json
import os
import secrets
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Response
from fastapi.security import APIKeyHeader
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, ValidationError
from pydantic_core import from_json

from assistant import NOT_THERE, ROLES, RULES, Answer, Assistant, numbered, supported
from cache import EXPIRY, AnswerCache, old_entries
from hybrid import Search
from tracing import EXPIRY_DAYS, Trace, traces
from tracing import clean_up as clean_up_traces

assistants = {}  # role -> Assistant, filled at startup
HOUR = 3600  # New in 6.6: how often the API cleans up, in seconds


def clean_up():
    """New in 6.6: deletes expired entries and those under an old rule from the cache, and
    traces after the expiry. Returns both numbers. The traces first: they are in a file,
    that also works if Qdrant is briefly gone."""
    old_traces = clean_up_traces()
    states = {a.cache.state for a in assistants.values()}
    cache = next(iter(assistants.values())).cache  # one collection for all roles
    return cache.clean_up(states), old_traces


async def every_hour():
    """New in 6.6: calls clean_up every hour, in a thread: the API stays free."""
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
    base = Assistant()
    for role, allowed in ROLES.items():
        assistant = copy.copy(base)  # its own search, the same models
        assistant.search = Search(base.search.client, base.search.model, allowed)
        assistant.cache = AnswerCache(assistant)  # New in 6.5: its own state per role
        assistants[role] = assistant
    gone, old_traces = clean_up()  # New in 6.6: the traces too, then every hour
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
    question: str


class Result(BaseModel):
    answer: str
    evidence: list[str]
    sources: list[str]


def notice():
    """New in 6.6: what the users need to know; the numbers come from the constants."""
    return "\n".join([
        "You are chatting with an AI assistant. Its answers can be wrong.",
        f"For troubleshooting, we keep questions and answers for {EXPIRY_DAYS} days. Names "
        "and other personal data are replaced automatically; this does not always work.",
        "Questions and answers without personal data and without sensitive topics are "
        f"reused for up to {EXPIRY // 3600} hours for everyone with your role and then "
        "deleted in the hourly clean-up.",
        "You can find more in your company's privacy notice."])


@app.get("/notice")
def read_notice():
    """New in 6.6: without a key, so that every interface shows it before the first question."""
    return {"notice": notice()}


@app.post("/answer")
def answer(request: Request, background: BackgroundTasks,
           role: str = Depends(role_from),
           trace: Trace = Depends(trace_of_request)) -> Result:
    """As in assistant.py: everything at once, when it is finished. New in 6.5: with cache.
    New in 6.6: remember runs after the answer has reached the caller."""
    assistant = assistants[role]
    trace.data.update(question=request.question, role=role)
    text, evidence, sources, chunks = assistant.respond(request.question, trace)
    trace.data["answer"] = text
    trace.finish()
    background.add_task(assistant.remember, request.question, text, evidence, chunks, trace)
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
def stream_answer(request: Request, background: BackgroundTasks,
                  role: str = Depends(role_from),
                  trace: Trace = Depends(trace_of_request)):
    """Sources at once, then the answer piece by piece, but only after the check.
    New in 6.6: remember is registered before the last event and runs afterwards."""
    assistant = assistants[role]
    trace.data.update(question=request.question, role=role)
    entry = assistant.from_cache(request.question, trace)
    if entry:  # New in 6.5: a hit comes all at once, there is nothing to wait for
        trace.data["answer"] = entry["answer"]
        yield ServerSentEvent(event="sources", data=entry["sources"])
        yield ServerSentEvent(event="text", data=entry["answer"])
        trace.finish()
        background.add_task(assistant.remember, request.question, entry["answer"],
                            entry["evidence"], None, trace)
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
    trace.finish()
    if shown is not None and complete(text):  # New in 6.5: only whole answers
        background.add_task(assistant.remember, request.question, shown, part["evidence"],
                            chunks, trace)
    else:  # New in 6.6: nothing for the cache, but detect for the trace
        background.add_task(assistant.remember, request.question, NOT_THERE, [], chunks, trace)
    if shown is None:  # not supported: when in doubt, not there, as in 5.1
        yield ServerSentEvent(event="text", data=NOT_THERE)
    else:
        yield ServerSentEvent(event="evidence", data=part["evidence"])
