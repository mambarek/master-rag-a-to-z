"""New in 8.5: a memory across conversations, as a profile with fixed fields.
The model proposes what to remember, with evidence. The code decides.
Only value and date are stored, never the text of the message.

uv run python user_profile.py say alex "I work in Leeds. Can I come to work by car?"
uv run python user_profile.py say alex "When is the office open?"
uv run python user_profile.py show alex
uv run python user_profile.py forget alex location      or: forget alex all
"""
import argparse
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from assistant import ROLES, Assistant, numbered, plain
from crag import ask_for
from graph import build_graph
from load import sentences

PROFILES = Path(__file__).parent / "profiles"  # one file per user
EXPIRY = 365  # days; older entries are deleted when loading
# A request that only a command fulfills. At a word start: "unforgettable" is none.
DELETE = re.compile(r"\b(forget|forgot|delete|erase|remove)", re.IGNORECASE)


@dataclass
class Field:
    description: str  # this is how it is in the prompt
    words: dict  # value -> word starts by which the code recognizes it in the evidence
    sentence: str  # this is how it goes in front of the question


FIELDS = {
    "location": Field("where they work. Value Bristol (the head office) or Leeds.",
                      {"Bristol": ("bristol", "head office"), "Leeds": ("leeds",)},
                      "I work in {}."),
}
VALUES = tuple(value for f in FIELDS.values() for value in f.words)

START = ("You read a message to the assistant of Northwind Ltd. "
         "Find sentences in it in which the person says something about themselves, "
         "and only for these fields:")
END = ("Per finding: evidence (the sentence word for word), field, value. "
       "Otherwise the list stays empty.")
REMEMBER = "\n".join([START, *(f"{n}: {f.description}" for n, f in FIELDS.items()), END])


class Finding(BaseModel):
    evidence: str
    field: Literal[tuple(FIELDS)]  # only these fields
    value: Literal[VALUES]  # only values that exist in a field


class Findings(BaseModel):
    findings: list[Finding]


def file_for(user):
    """The user ID becomes part of the file name: only lower case letters, digits, hyphen, at
    most 30 characters. In production it comes from the login, here it is an argument for trying
    things out."""
    if len(user) > 30 or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", user):
        raise SystemExit(f"Invalid user ID: {user!r}")
    return PROFILES / f"profile-{user}.json"


def recognized(field, value, evidence):
    """Is the value in the evidence? At a word start: "Leeds-based" counts."""
    words = FIELDS[field].words.get(value, ())
    return any(re.search(rf"\b{w}", evidence, re.IGNORECASE) for w in words)


def verified(findings, message):
    """Only what has evidence: the evidence is a whole sentence of the message, and the value is
    in it. If the model proposes two values for one field, neither counts."""
    whole_sentences = {plain(s) for s in sentences(message)}
    values = {}
    for f in findings:
        values.setdefault(f.field, set()).add(f.value)
    good = []
    for f in findings:
        evidence = plain(f.evidence)
        if (evidence and evidence in whole_sentences and recognized(f.field, f.value, f.evidence)
                and len(values[f.field]) == 1):
            good.append(f)
    return good


def valid(field, entry, today):
    """A known field, a known value, a date within the expiry period."""
    if field not in FIELDS or not isinstance(entry, dict):
        return False
    if entry.get("value") not in FIELDS[field].words:
        return False
    try:
        return (today - date.fromisoformat(entry["date"])).days <= EXPIRY
    except (KeyError, TypeError, ValueError):
        return False


def load_profile(user, today=None):
    """The profile. Whatever has expired or does not fit is deleted on the way."""
    today = today or date.today()
    path = file_for(user)
    if not path.exists():
        return {}
    try:
        profile = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        profile = None  # broken: gets deleted
    entries = profile.items() if isinstance(profile, dict) else []
    clean = {field: {"value": e["value"], "date": e["date"]} for field, e in entries
             if valid(field, e, today)}
    if clean != profile:
        save(user, clean)
    return clean


def save(user, profile):
    """An empty profile is no file."""
    path = file_for(user)
    if not profile:
        path.unlink(missing_ok=True)
        return
    PROFILES.mkdir(exist_ok=True)
    text = json.dumps(profile, ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def wants_deletion(message):
    """A request to delete in the chat: the code recognizes it by words and shows the command."""
    return bool(DELETE.search(message))


def proposals(client, message):
    """What the model would remember. Nothing is remembered from a request to delete."""
    if wants_deletion(message):
        return []
    proposal = ask_for(client, REMEMBER, message, Findings)
    return proposal.findings if proposal else []


def adopt(profile, remembered, today):
    """Same field: the new value replaces the old one. Without the evidence."""
    for f in remembered:
        profile[f.field] = {"value": f.value, "date": today.isoformat()}
    return profile


def remember(client, user, message, today=None):
    """One model call before the answer. Only the person's message is read."""
    today = today or date.today()
    remembered = verified(proposals(client, message), message)
    if remembered:
        save(user, adopt(load_profile(user, today), remembered, today))
    return remembered


def forget(user, field):
    """Deleting by command, never by the model. field="all" deletes the whole file."""
    profile = {} if field == "all" else load_profile(user)
    profile.pop(field, None)
    save(user, profile)


def with_profile(profile, question):
    """The profile as a sentence in front of the question: I work in Leeds. Can I …"""
    front = " ".join(FIELDS[f].sentence.format(e["value"]) for f, e in profile.items()
                     if f in FIELDS)
    if not front or question.startswith(front):
        return question
    return f"{front} {question}"


def respond(assistant, graph, profile, question, variant="in_front"):
    """without: do not use the profile. in_front: the profile in front of the question,
    everywhere. search: only the search sees the profile, the grading and the answer do not."""
    full = with_profile(profile, question)
    asked = full if variant == "in_front" else question
    search_question = full if variant == "search" else ""  # empty: search with the question
    s = graph.invoke({"question": asked, "search_question": search_question, "searches": 0,
                      "chunks": [], "trace": None})
    text, _ = assistant.decide(asked, numbered(s["chunks"]))
    return text, s["chunks"], s["way"]


def show(user):
    profile = load_profile(user)
    if not profile:
        print(f"Nothing is stored about {user}.")
    for field, e in profile.items():
        day = date.fromisoformat(e["date"])
        print(f"{field}: {e['value']}  (remembered on {day.day} {day:%B %Y})")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    say = commands.add_parser("say", help="remember, then answer")
    say.add_argument("user")
    say.add_argument("message")
    say.add_argument("--role", choices=ROLES, default="everyone")  # never from the profile
    commands.add_parser("show", help="what is stored").add_argument("user")
    away = commands.add_parser("forget", help="delete")
    away.add_argument("user")
    away.add_argument("field", choices=[*FIELDS, "all"])
    args = parser.parse_args()
    if args.command == "show":
        return show(args.user)
    if args.command == "forget":
        forget(args.user, args.field)
        return print(f"Forgotten: {args.field}")
    file_for(args.user)  # check the ID before models load
    assistant = Assistant(args.role)
    before = load_profile(args.user)
    for f in remember(assistant.client, args.user, args.message):
        old = before.get(f.field, {}).get("value")
        print(f"Remembered: {f.field} = {f.value}" + (f" (before {old})" if old else "")
              + f", from “{f.evidence}”")
    if wants_deletion(args.message):
        print(f"Deleting only works by command: user_profile.py forget {args.user} <field|all>")
    profile = load_profile(args.user)
    text, chunks, _ = respond(assistant, build_graph(assistant), profile, args.message)
    print(f"Question: {with_profile(profile, args.message)}\nAnswer: {text}")
    for n, c in enumerate(chunks, 1):
        print(f"[{n}] {c.provenance}")


if __name__ == "__main__":
    main()
