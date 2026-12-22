"""New in 8.2: the tables of Northwind Ltd in SQLite, and reading SQL from the model safely.

uv run python database.py     builds northwind.db from tables.sql
"""
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
SOURCE = HERE / "tables.sql"  # as text in the repository, readable on GitHub
FILE = HERE / "northwind.db"  # gets built, not checked in

# role -> tables it may read
TABLES = {"everyone": ["courses"], "hr": ["courses", "leave_accounts"]}
# functions without side effects; the guard turns down everything else
FUNCTIONS = frozenset({
    "count", "sum", "total", "avg", "min", "max", "round", "abs",
    "lower", "upper", "length", "substr", "instr", "replace", "trim", "like", "glob",
    "coalesce", "ifnull", "nullif", "iif", "date", "strftime", "julianday"})
ROWS = 50  # at most this many rows come back
TIMEOUT = 1.0  # seconds, then SQLite stops


def build(file=None, source=SOURCE):
    """Builds the file anew from tables.sql every time."""
    file = file or FILE
    file.unlink(missing_ok=True)
    con = sqlite3.connect(file)
    try:
        con.executescript(source.read_text(encoding="utf-8"))
    finally:
        con.close()


def connect(file=None):
    """Read only: mode=ro in the URI. as_uri() writes special characters such as # correctly."""
    file = file or FILE  # looked up only here: tests set FILE to a file of their own
    if not file.exists():
        raise SystemExit("northwind.db is missing. First: uv run python database.py")
    return sqlite3.connect(file.resolve().as_uri() + "?mode=ro", uri=True)


def examples(con, table, n=3):
    # the name comes from TABLES, never from the model
    cur = con.execute(f"SELECT * FROM {table} LIMIT {n}")
    head = [d[0] for d in cur.description]
    return f"Example rows from {table}:\n" + "\n".join(
        " | ".join(f"{k}={v}" for k, v in zip(head, row)) for row in cur.fetchall())


def description(tables, file=None):
    """What the model learns about the tables: CREATE TABLE and three example rows."""
    con = connect(file)
    try:
        query = "SELECT sql FROM sqlite_master WHERE name = ?"
        schema = [con.execute(query, (t,)).fetchone()[0] for t in tables]
        return "\n\n".join([*schema, *(examples(con, t) for t in tables)])
    finally:
        con.close()


@dataclass
class Extract:
    columns: list[str]
    rows: list[tuple]
    cut: bool  # there were more than ROWS
    tables_read: list[str]  # tables the guard allowed to be read
    error: str | None  # only for the trace, never for the user


def guard(tables):
    """The authorizer: SQLite asks it for permission before every step of the query."""
    tables_read = []

    def check(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        # for SQLITE_READ, arg1 is the table and arg2 the column
        if action == sqlite3.SQLITE_READ and arg1 in tables:
            if arg1 not in tables_read:
                tables_read.append(arg1)
                tables_read.sort()
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY  # writing, ATTACH, PRAGMA, other tables, ...

    return check, tables_read


def read(sql, tables, file=None, timeout=TIMEOUT):
    """Runs SQL from the model, secured five times. Never raises: errors are in the extract."""
    if not sql.strip().lower().startswith(("select", "with")):
        return Extract([], [], False, [], "SELECT only")
    check, tables_read = guard(tables)
    con = None
    try:
        con = connect(file)  # 1. read only
        con.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        con.set_authorizer(check)  # 2. allowlist
        end = time.monotonic() + timeout
        con.set_progress_handler(lambda: time.monotonic() > end, 10_000)  # 3. time limit
        cur = con.execute(sql)  # 4. execute takes exactly one statement
        rows = cur.fetchmany(ROWS + 1)  # 5. at most ROWS, one more to notice
        columns = [d[0] for d in cur.description or []]
        return Extract(columns, rows[:ROWS], len(rows) > ROWS, tables_read, None)
    except (sqlite3.Error, ValueError, SystemExit) as e:  # ValueError: invalid text
        return Extract([], [], False, tables_read, f"{type(e).__name__}: {e}")
    finally:
        if con is not None:
            con.close()


def empty(extract):
    """No rows, or only NULL (for example AVG over nothing)."""
    return all(v is None for row in extract.rows for v in row)


def main():
    build()
    con = connect()
    for table in ("courses", "leave_accounts"):
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"{table}: {n} rows")
    con.close()


if __name__ == "__main__":
    main()
