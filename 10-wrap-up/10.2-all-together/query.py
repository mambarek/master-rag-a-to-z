"""New in 8.2: text-to-SQL. The model writes a query, read() runs it safely, the model puts
the result into sentences.

uv run python query.py "How many courses are there in Leeds?"
uv run python query.py --role hr "How much leave does the Sales team have left?"
uv run python query.py --role everyone --sql "DELETE FROM courses"    fixed SQL, no model
"""
import argparse
from dataclasses import dataclass

from pydantic import BaseModel

from crag import ask_for
from database import TABLES, Extract, description, empty, read

TASK = """You write SQLite queries for the database of Northwind Ltd.
sql: exactly one query with SELECT that answers the question. Read only.
If the answer is in none of these tables, sql stays empty."""

EXPLAIN = """You answer a question from the result of a database query of Northwind \
Ltd.
answer: the answer to the question in at most two short sentences, only with values from \
the result.
Decimal numbers rounded to one place."""

# The user never sees why a query failed: error texts name tables.
REFUSED = "I cannot answer that from the tables."
NO_ENTRIES = "There are no entries for that in the tables."
TOTAL = 4000  # characters in the result: prompt, result and answer fit into 4096 tokens


class Query(BaseModel):
    sql: str


class Explained(BaseModel):
    answer: str


@dataclass
class Evaluated:
    text: str  # what the user reads
    sql: str
    extract: Extract | None  # None if nothing was read


def prompt(role):
    """The model only sees the tables the role may read."""
    return f"{TASK}\n\nSchema:\n{description(TABLES[role])}"


def result_text(extract, rows=20, chars=100, total=TOTAL):
    """The result for the model: at most 20 rows and 4000 characters, long cells cut.
    Whole rows stay whole; only a first row that is too long gets cut off."""
    def cell(value):
        text = str(value)
        return text[:chars] + "…" if len(text) > chars else text

    parts, length = [], 0
    cut = extract.cut or len(extract.rows) > rows
    for row in extract.rows[:rows]:
        part = " | ".join(f"{c}={cell(v)}" for c, v in zip(extract.columns, row))
        if length + len(part) > total:  # if the row no longer fits, the result ends
            if not parts:
                parts.append(part[:total] + "…")
            cut = True
            break
        parts.append(part)
        length += len(part) + 1  # with the line break
    if cut:
        parts.append("(cut)")
    return "\n".join(parts)


def evaluate(assistant, question, role, trace):
    """Write the query, read, explain. Every step can fail, none raises."""
    with trace.span("query") as s:
        query = ask_for(assistant.client, prompt(role), f"Question: {question}", Query)
        sql = query.sql.strip() if query else ""
        s["sql"], s["invalid"] = sql, query is None
    if not sql:  # invalid or empty: the tables do not answer the question
        return Evaluated(REFUSED, sql, None)
    with trace.span("read") as s:
        extract = read(sql, TABLES[role])
        s.update(rows=len(extract.rows), cut=extract.cut, tables_read=extract.tables_read,
                 error=extract.error)  # errors stay in the trace
    if extract.error or not extract.tables_read:  # without a table: values the model made up
        return Evaluated(REFUSED, sql, extract)
    if empty(extract):  # no model needed for that
        return Evaluated(NO_ENTRIES, sql, extract)
    with trace.span("explain") as s:
        result = result_text(extract)
        message = f"Question: {question}\n\nQuery: {sql}\n\nResult:\n{result}"
        explained = ask_for(assistant.client, EXPLAIN, message, Explained)
        text = explained.answer.strip() if explained else ""
        s["invalid"] = not text
    return Evaluated(text or REFUSED, sql, extract)


def json_value(value):
    return value.hex() if isinstance(value, bytes) else value  # JSON has no bytes


def for_client(evaluated, rows=5):
    """What the client may show of the query: only after a successful read."""
    extract = evaluated.extract
    if extract is None or extract.error or not extract.tables_read:
        return None
    return {"sql": evaluated.sql, "columns": extract.columns,
            "rows": [[json_value(v) for v in row] for row in extract.rows[:rows]]}


def main():
    parser = argparse.ArgumentParser(description="text-to-SQL for the tables")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--role", choices=sorted(TABLES), default="everyone")
    parser.add_argument("--sql", help="send fixed SQL only through read(), without a model")
    args = parser.parse_args()
    if args.sql:
        extract = read(args.sql, TABLES[args.role])
        print(f"refused: {extract.error}" if extract.error else result_text(extract))
        return
    from assistant import Assistant  # loads the models, so only here
    from tracing import Trace

    trace = Trace()
    evaluated = evaluate(Assistant(args.role), args.question, args.role, trace)
    print(f"SQL: {evaluated.sql or '(empty)'}")
    if evaluated.extract:  # the developer's view: with the error text
        e = evaluated.extract
        print(f"refused: {e.error}" if e.error else result_text(e))
    print(f"\n{evaluated.text}")


if __name__ == "__main__":
    main()
