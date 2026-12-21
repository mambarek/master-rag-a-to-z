"""The rules from 7.2, without a framework. Now the server uses them."""
import json
from datetime import date, timedelta
from pathlib import Path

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


# The search from 6.3. In 7.2 it was in the agent, now the server needs it.

def cited(text, provenances):
    """Only the sources that the text cites with [1], [2] …, and each only once."""
    sources = []
    for number, provenance in enumerate(provenances, 1):
        if f"[{number}]" in text and provenance not in sources:
            sources.append(provenance)
    return sources


def search_with(assistant):
    """The search from 6.3 for the tool: checked answer and cited sources."""
    from assistant import numbered
    from graph import build_graph, find_in_graph

    # New in 7.4: the search checks its hits (CRAG), as a graph.
    graph = build_graph(assistant)

    def search(question):
        chunks, _ = find_in_graph(graph, question)
        text, _ = assistant.decide(question, numbered(chunks))
        return text, cited(text, [c.provenance for c in chunks])
    return search
