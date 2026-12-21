"""New in 7.1: tools for the agent. The model asks for them, we run them."""
import json
from datetime import date, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

PORTAL = Path(__file__).with_name("hr_portal.json")  # the made-up HR portal
REQUESTS = Path(__file__).with_name("leave_requests.jsonl")  # submitted requests, one per line
NOTICE_DAYS = 14
NOTICE_SENTENCE = "Requests go to your team lead at least two weeks in advance."  # leave.md


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown arguments are an error
    question: str


class NoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")  # no person either: we know who is asking


class RequestArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: date
    end: date


def describe(name, text, arguments):
    """A tool as the interface expects it: name, description, schema."""
    return {"type": "function", "function": {
        "name": name, "description": text, "parameters": arguments.model_json_schema()}}


TOOLS = [
    describe("search_handbook", "Searches the handbook of Northwind Ltd. Returns a "
             "checked answer with sources.", SearchArguments),
    describe("remaining_leave", "Returns the leave account of the signed-in person: "
             "entitlement, taken, requested and remaining.", NoArguments),
    describe("request_leave", "Requests leave for the signed-in person in the HR "
             "portal. The person is asked beforehand.", RequestArguments),
]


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


class Toolbox:
    """Runs what the model asks for, for exactly one signed-in person."""

    def __init__(self, person, today, confirm, search=None, portal=PORTAL,
                 requests=REQUESTS):
        self.person, self.today, self.confirm = person, today, confirm
        self.search, self.portal, self.requests = search, portal, requests
        self.sources = []  # checked sources from all searches, for the output at the end

    def call(self, name, arguments):
        """One wish of the model: name and arguments as JSON text, back JSON text."""
        tools = {"search_handbook": (self.search_handbook, SearchArguments),
                 "remaining_leave": (self.remaining_leave, NoArguments),
                 "request_leave": (self.request_leave, RequestArguments)}
        if name not in tools:
            return as_text({"error": f"Unknown tool: {name}"})
        function, model = tools[name]
        try:
            args = model.model_validate_json(arguments or "{}")
        except ValidationError as error:
            reasons = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                                for e in error.errors())
            hint = " Date in the format YYYY-MM-DD." if model is RequestArguments else ""
            return as_text({"error": f"Invalid arguments ({reasons}).{hint}"})
        return as_text(function(**args.model_dump()))

    def search_handbook(self, question):
        answer, sources = self.search(question)
        self.sources += [s for s in sources if s not in self.sources]
        return {"answer": answer, "sources": sources}

    def remaining_leave(self):
        return account(self.person, self.portal, self.requests)

    def request_leave(self, start, end):
        """First the rules, then the question to the person. Written only after a yes."""
        if end < start:
            return {"error": "The end is before the start."}
        earliest = self.today + timedelta(days=NOTICE_DAYS)
        if start < earliest:  # with the earliest day the model can help further
            return {"error": NOTICE_SENTENCE, "earliest_start": earliest.isoformat()}
        days = working_days(start, end)
        if days == 0:
            return {"error": "There is no working day in this period."}
        for old in requests_of(self.person, self.requests):
            first, last = date.fromisoformat(old["start"]), date.fromisoformat(old["end"])
            if start <= last and first <= end:  # the two periods overlap
                return {"error": "There is already a request for this period."}
        remaining = account(self.person, self.portal, self.requests)["remaining"]
        if days > remaining:
            return {"error": f"Only {remaining} days of leave left, the request would be {days}."}
        unit = "working day" if days == 1 else "working days"
        question = f"Submit the request from {written(start)} to {written(end)} ({days} {unit})?"
        if not self.confirm(question):
            return {"declined": "Not confirmed, nothing was requested."}
        request = {"start": start.isoformat(), "end": end.isoformat(), "working_days": days}
        with self.requests.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"person": self.person, **request}) + "\n")
        return {"requested": request, "remaining": remaining - days}
