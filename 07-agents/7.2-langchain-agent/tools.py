"""New in 7.2: the same three tools as in 7.1, now with @tool from LangChain."""
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from langchain.tools import ToolRuntime, tool
from pydantic import ValidationError

PORTAL = Path(__file__).with_name("hr_portal.json")  # the made-up HR portal
REQUESTS = Path(__file__).with_name("leave_requests.jsonl")  # submitted requests, one per line
NOTICE_DAYS = 14
NOTICE_SENTENCE = "Requests go to your team lead at least two weeks in advance."  # leave.md


# The rules, without a framework and exactly as in 7.1

def working_days(start, end):
    """Monday to Friday from start to end, both days counted."""
    days = (start + timedelta(days=n) for n in range((end - start).days + 1))
    return sum(day.weekday() < 5 for day in days)  # weekday: Monday 0 to Sunday 6


def requests_of(person, requests=REQUESTS):
    """All submitted requests of one person."""
    if not requests.exists():
        return []
    lines = requests.read_text(encoding="utf-8").splitlines()
    return [request for request in map(json.loads, lines) if request["person"] == person]


def account(person, portal=PORTAL, requests=REQUESTS):
    """The leave account of one person. Requested days already count."""
    data = json.loads(portal.read_text(encoding="utf-8"))["people"][person]
    requested = sum(request["working_days"] for request in requests_of(person, requests))
    remaining = data["entitlement"] - data["taken"] - requested
    return {"entitlement": data["entitlement"], "taken": data["taken"],
            "requested": requested, "remaining": remaining}


def as_text(result):
    """Tool results go back to the model as JSON text."""
    return json.dumps(result, ensure_ascii=False)


def written(day):
    """A date as in the handbook: 3 May 2027."""
    return f"{day.day} {day:%B %Y}"


def check_request(person, today, start, end, portal=PORTAL, requests=REQUESTS):
    """The rules from 7.1 in the same order. None means: the request goes through."""
    if end < start:
        return {"error": "The end is before the start."}
    earliest = today + timedelta(days=NOTICE_DAYS)
    if start < earliest:  # with the earliest day the model can help further
        return {"error": NOTICE_SENTENCE, "earliest_start": earliest.isoformat()}
    days = working_days(start, end)
    if days == 0:
        return {"error": "There is no working day in this period."}
    for old in requests_of(person, requests):
        first, last = date.fromisoformat(old["start"]), date.fromisoformat(old["end"])
        if start <= last and first <= end:  # the two periods overlap
            return {"error": "There is already a request for this period."}
    remaining = account(person, portal, requests)["remaining"]
    if days > remaining:
        return {"error": f"Only {remaining} days of leave left, the request would be {days}."}
    return None


def name_of(person, portal=PORTAL):
    """The name of a person from the HR portal, for the question to the person."""
    return json.loads(portal.read_text(encoding="utf-8"))["people"][person]["name"]


def confirmation(name, start, end):
    """The question to the person as in 7.1, plus whom the request would be for."""
    days = working_days(start, end)
    unit = "working day" if days == 1 else "working days"
    span = f"{written(start)} to {written(end)} ({days} {unit})"
    return f"Submit the request for {name}: {span}?"


# What the tools need on every run. The model sees none of it.

@dataclass
class Context:
    person: str  # the signed-in person: comes from the sign-in, not from the model
    today: date
    search: Callable[[str], tuple[str, list[str]]] | None = None  # the search from 6.3
    portal: Path = PORTAL
    requests: Path = REQUESTS
    sources: list[str] = field(default_factory=list)  # cited sources of all searches


# The tools: @tool builds name and schema from the function. The description would otherwise
# be the docstring; here we pass the text from 7.1 word for word, because it is part of the
# prompt.

@tool(description="Searches the handbook of Northwind Ltd. Returns a checked answer with "
                  "sources.")
def search_handbook(question: str, runtime: ToolRuntime[Context]) -> str:
    context = runtime.context
    answer, sources = context.search(question)
    context.sources += [s for s in sources if s not in context.sources]
    return as_text({"answer": answer, "sources": sources})


@tool(description="Returns the leave account of the signed-in person: entitlement, taken, "
                  "requested and remaining.")
def remaining_leave(runtime: ToolRuntime[Context]) -> str:
    context = runtime.context
    return as_text(account(context.person, context.portal, context.requests))


@tool(description="Requests leave for the signed-in person in the HR portal. The person is "
                  "asked beforehand.")
def request_leave(start: date, end: date, runtime: ToolRuntime[Context]) -> str:
    context = runtime.context  # the middleware has already asked before the tool runs
    error = check_request(context.person, context.today, start, end, context.portal,
                          context.requests)
    if error:  # the safety lies in the tool, not in the middleware
        return as_text(error)
    days = working_days(start, end)
    request = {"start": start.isoformat(), "end": end.isoformat(), "working_days": days}
    with context.requests.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"person": context.person, **request}) + "\n")
    remaining = account(context.person, context.portal, context.requests)["remaining"]
    return as_text({"requested": request, "remaining": remaining})


TOOLS = [search_handbook, remaining_leave, request_leave]


def period(arguments):
    """start and end, checked with the schema of the tool. None if it does not fit."""
    try:
        request = request_leave.tool_call_schema.model_validate(arguments)
    except ValidationError:
        return None
    return request.start, request.end
