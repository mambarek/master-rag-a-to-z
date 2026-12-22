"""New in 8.2: self-query for the course catalogue. The model fills in a form, the code builds
a filter for Qdrant from it. The model picks from the hits, the code writes the answer.

uv run python courses.py --create                            create the collection courses
uv run python courses.py "Leadership courses in Bristol?"    one question, step by step
uv run python courses.py --without-filter "..."              the same question without a filter
"""
import argparse
import calendar
import sqlite3
from datetime import date
from typing import Literal

from pydantic import BaseModel
from qdrant_client.models import (DatetimeRange, Distance, FieldCondition, Filter,
                                  MatchValue, PayloadSchemaType, PointStruct, Range,
                                  VectorParams)

from crag import Grade, ask_for
from database import connect

COLLECTION = "courses"
COUNT = 5  # this many candidates go to the model to choose from
NO_COURSE = "I found no matching course for that."
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

HEAD = "You get a question about the training catalogue of Northwind Ltd."
FIELDS = """search_text: what it is about in content, without place, price and period.
location: Bristol, Leeds or online, only if the question names a place, otherwise null.
max_price: the highest allowed price in pounds, only if the question names a limit, \
otherwise null.
start_from, start_until: period for the first day of the course as YYYY-MM-DD, only if the \
question names one, otherwise null."""

SELECTION = """You check courses from the training catalogue of Northwind Ltd \
before someone recommends them.
relevant: the numbers of the courses that fit the question. If none fits, the list stays \
empty."""


class Wish(BaseModel):
    """The form: what the question is looking for, and the conditions it names."""
    search_text: str
    location: Literal["Bristol", "Leeds", "online"] | None  # the three places of the table
    max_price: int | None
    start_from: str | None  # as text: the model sometimes writes "0000-00-00"
    start_until: str | None


def period():
    """First and last month of the catalogue, read from the table."""
    con = connect()
    try:
        query = "SELECT MIN(start_date), MAX(start_date) FROM courses"
        first, last = con.execute(query).fetchone()
    finally:
        con.close()
    start, end = date.fromisoformat(first), date.fromisoformat(last)
    last_day = calendar.monthrange(end.year, end.month)[1]
    return date(start.year, start.month, 1), date(end.year, end.month, last_day)


def form_prompt():
    start, end = period()
    year = "" if start.year == end.year else f" {start.year}"
    catalogue = (f"The catalogue covers {MONTHS[start.month - 1]}{year} "
                 f"to {MONTHS[end.month - 1]} {end.year}.")
    return f"{HEAD} {catalogue}\n{FIELDS}"


def as_date(text, period):
    """A valid date in the years of the catalogue, otherwise None."""
    try:
        d = date.fromisoformat(text or "")
    except ValueError:
        return None
    return d if period[0].year <= d.year <= period[1].year else None


def conditions(wish, period):
    """Cleans up the form: what cannot be a condition counts as none."""
    start, end = as_date(wish.start_from, period), as_date(wish.start_until, period)
    if start and end and start <= period[0] and end >= period[1]:
        start = end = None  # the whole catalogue: no condition
    price = wish.max_price if wish.max_price and wish.max_price > 0 else None
    return {"location": wish.location, "max_price": price, "start_from": start,
            "start_until": end}


def filter_from(c):
    """A filter for Qdrant from the conditions; without a condition None."""
    parts = []
    if c["location"]:
        parts.append(FieldCondition(key="location", match=MatchValue(value=c["location"])))
    if c["max_price"]:
        parts.append(FieldCondition(key="price", range=Range(lte=c["max_price"])))
    if c["start_from"] or c["start_until"]:
        start = f"{c['start_from']}T00:00:00Z" if c["start_from"] else None  # RFC 3339
        end = f"{c['start_until']}T23:59:59Z" if c["start_until"] else None
        parts.append(FieldCondition(key="start_date", range=DatetimeRange(gte=start, lte=end)))
    return Filter(must=parts) if parts else None


def read_courses(ids=None):
    """Courses as dictionaries, in the order of ids. Fixed SQL in the code."""
    con = connect()
    con.row_factory = sqlite3.Row  # rows with column names
    try:
        every = {r["id"]: dict(r) for r in con.execute("SELECT * FROM courses ORDER BY id")}
    finally:
        con.close()
    if ids is None:
        return list(every.values())
    return [every[i] for i in ids if i in every]


def days(n):
    return "1 day" if n == 1 else f"{n} days"


def sentence(course):
    """A course as a sentence for embedding and for the selection."""
    where = "online" if course["location"] == "online" else f"in {course['location']}"
    return (f"{course['title']} ({course['topic']}), {where}, from {course['start_date']}, "
            f"{days(course['days'])}, £{course['price']:,}: {course['description']}")


def create(client, model):
    """Builds the collection anew: first the indexes for the filter fields, then the points."""
    courses = read_courses()
    vectors = model.encode([sentence(c) for c in courses], normalize_embeddings=True)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=VectorParams(
        size=len(vectors[0]), distance=Distance.COSINE))
    for field, kind in (("location", PayloadSchemaType.KEYWORD),
                        ("price", PayloadSchemaType.INTEGER),
                        ("start_date", PayloadSchemaType.DATETIME)):
        client.create_payload_index(COLLECTION, field, field_schema=kind)
    points = [PointStruct(id=c["id"], vector=v.tolist(), payload={
        "id": c["id"], "location": c["location"], "price": c["price"],
        "start_date": f"{c['start_date']}T00:00:00Z"}) for c, v in zip(courses, vectors)]
    client.upsert(COLLECTION, points=points)
    return len(points)


def long_date(text):
    """2027-01-20 -> 20 January 2027, without the locale of the computer."""
    d = date.fromisoformat(text)
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def answer(courses):
    """The code writes the answer from the rows of the table: nothing is made up."""
    if not courses:
        return NO_COURSE
    parts = [f"{c['title']}, {c['location']}, from {long_date(c['start_date'])}, "
             f"{days(c['days'])}, £{c['price']:,}." for c in courses]
    return "Matching courses: " + " ".join(parts)


def source(course):
    return f"Course catalogue no. {course['id']}: {course['title']}"


def conditions_text(c):
    """For the trace: dates as text, so that they fit into JSON."""
    return {k: str(v) if isinstance(v, date) else v for k, v in c.items()}


def find_courses(assistant, question, trace, with_filter=True):
    """Form, filter, search, selection. Returns the answer and the chosen courses."""
    with trace.span("wish") as s:
        wish = ask_for(assistant.client, form_prompt(), f"Question: {question}", Wish)
        s["raw"] = wish.model_dump() if wish else None
        s["invalid"] = wish is None
        cond = conditions(wish, period()) if wish else None
        s["cleaned"] = conditions_text(cond) if cond else None
    with trace.span("course_search") as s:
        search_text = wish.search_text.strip() if wish else ""
        search_text = search_text or question  # no form or no search text: the question itself
        flt = filter_from(cond) if cond and with_filter else None
        s["search_text"] = search_text
        s["filter"] = conditions_text(cond) if flt else None
        vector = assistant.search.model.encode(search_text, normalize_embeddings=True).tolist()
        hits = assistant.search.client.query_points(
            COLLECTION, query=vector, query_filter=flt, limit=COUNT).points
        ids = [p.id for p in hits]
        s["candidates"] = ids
    candidates = read_courses(ids)
    if not candidates:
        return NO_COURSE, []
    listing = "\n\n".join(f"[{n}] {sentence(c)}" for n, c in enumerate(candidates, 1))
    with trace.span("selection") as s:
        message = f"Courses:\n\n{listing}\n\nQuestion: {question}"
        grade = ask_for(assistant.client, SELECTION, message, Grade)
        s["invalid"] = grade is None
        numbers = dict.fromkeys(grade.relevant if grade else [])  # each only once
        chosen = [candidates[n - 1] for n in numbers if 1 <= n <= len(candidates)]
        s["chosen"] = [c["id"] for c in chosen]
    return answer(chosen), chosen


def main():
    parser = argparse.ArgumentParser(description="self-query for the course catalogue")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--create", action="store_true",
                        help="create the collection courses anew")
    parser.add_argument("--without-filter", action="store_true",
                        help="only the search text, no filter")
    args = parser.parse_args()
    from assistant import Assistant  # loads the models, so only here
    from tracing import Trace

    assistant = Assistant()
    if args.create:
        n = create(assistant.search.client, assistant.search.model)
        print(f"Collection {COLLECTION}: {n} courses")
        return
    trace = Trace()
    text, _ = find_courses(assistant, args.question, trace, with_filter=not args.without_filter)
    for span in trace.spans:
        print(f"{span['name']}: {span['data']}")
    print(f"\n{text}")


if __name__ == "__main__":
    main()
