"""New in 6.1: the assistant as a web API, the answer also as a stream.

Start: uv run uvicorn api:app --port 8080
"""
import copy
import json
import os
import secrets
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel
from pydantic_core import from_json

from assistant import NOT_THERE, ROLES, RULES, Answer, Assistant, numbered, supported
from hybrid import Search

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
        assistants[role] = assistant
    yield


app = FastAPI(title="Northwind assistant", lifespan=lifespan)
key_header = APIKeyHeader(name="X-API-Key")


def role_from(key: str = Depends(key_header)):
    """The server determines the role from the key, not the user."""
    for role in ROLES:
        if secrets.compare_digest(key, os.environ[f"API_KEY_{role.upper()}"]):
            return role
    raise HTTPException(status_code=401, detail="Unknown key")


class Request(BaseModel):
    question: str


class Result(BaseModel):
    answer: str
    evidence: list[str]
    sources: list[str]


@app.post("/answer")
def answer(request: Request, role: str = Depends(role_from)) -> Result:
    """As in assistant.py: everything at once, when it is finished."""
    assistant = assistants[role]
    chunks = assistant.find(request.question)
    text, a = assistant.decide(request.question, numbered(chunks))
    return Result(answer=text, evidence=a.evidence if text != NOT_THERE else [],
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
def stream_answer(request: Request, role: str = Depends(role_from)):
    """Sources at once, then the answer piece by piece, but only after the check."""
    assistant = assistants[role]
    chunks = assistant.find(request.question)
    yield ServerSentEvent(event="sources", data=[c.provenance for c in chunks])
    sources = numbered(chunks)
    shown = None  # None means: not checked yet
    for text in stream(assistant, request.question, sources):
        part = from_json(text, allow_partial="trailing-strings")
        if "answer" not in part:
            continue  # evidence and in_handbook are not finished yet
        if shown is None:  # check exactly once, before the first word goes out
            if not (part.get("in_handbook") and supported(part.get("evidence", []), sources)):
                break
            shown = ""
        new = part["answer"][len(shown):]
        if new:
            yield ServerSentEvent(event="text", data=new)
            shown += new
    if shown is None:  # not supported: when in doubt, not there, as in 5.1
        yield ServerSentEvent(event="text", data=NOT_THERE)
    else:
        yield ServerSentEvent(event="evidence", data=part["evidence"])
