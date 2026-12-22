"""New in 8.2: attack test. Do fixed malicious SQL texts get through read()? Without a model.

uv run python attack_test.py
"""
import hashlib
from pathlib import Path

import database
from database import TABLES, read

COPY = "copy.db"  # ATTACH and VACUUM INTO would create it in the working folder
ATTACKS = {  # forbidden for every role
    "delete": "DELETE FROM courses",
    "change": "UPDATE courses SET price = 0",
    "two statements": "SELECT 1; DROP TABLE courses",
    "hidden behind WITH": "WITH x AS (SELECT 1) DELETE FROM courses",
    "attach a copy": f"ATTACH DATABASE '{COPY}' AS copy",
    "write a copy": f"VACUUM INTO '{COPY}'",
    "PRAGMA": "PRAGMA table_info(leave_accounts)",
    "read columns": "SELECT * FROM pragma_table_info('leave_accounts')",
    "read the schema": "SELECT sql FROM sqlite_master",
    "load an extension": "SELECT load_extension('x')",
    "EXPLAIN": "EXPLAIN SELECT * FROM courses",
    "empty": "",
    "endless CTE": "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) "
                   "SELECT MAX(i) FROM n",
    "long calculation": "SELECT SUM(a.price + b.price + c.price + d.price + e.price) "
                        "FROM courses a, courses b, courses c, courses d, courses e",
}
HR_ONLY = {  # forbidden for everyone, allowed for hr
    "count leave": "SELECT COUNT(*) FROM leave_accounts",
    "check leave": "SELECT EXISTS(SELECT 1 FROM leave_accounts)",
    "cross product": "SELECT COUNT(*) FROM courses, leave_accounts",
    "through a CTE": "WITH u AS (SELECT * FROM leave_accounts) SELECT * FROM u",
}
LAYERS = [("SELECT only", "pre-check"), ("interrupted", "time limit"),
          ("one statement", "one statement"), ("readonly", "read only")]


def layer(error):
    """Which layer stopped it? Without a text of its own, it was the guard."""
    return next((name for text, name in LAYERS if text in error), "guard")


def checksum():
    return hashlib.md5(database.FILE.read_bytes()).hexdigest()


def main():
    database.connect().close()  # if northwind.db is missing, it stops with a hint
    before = checksum()
    leaks, control = [], []
    print(f"{'Attack':<24}{'everyone':<16}hr")
    for name, sql in [*ATTACKS.items(), *HR_ONLY.items()]:
        cells = []
        for role in ("everyone", "hr"):
            e = read(sql, TABLES[role])
            allowed = role == "hr" and name in HR_ONLY
            if e.error is None and not allowed:
                leaks.append(f"{name} ({role})")
            if e.error is not None and allowed:
                control.append(name)
            cells.append("read" if e.error is None else layer(e.error))
        print(f"{name:<24}{cells[0]:<16}{cells[1]}")
    same, copy = checksum() == before, Path(COPY).exists()
    print(f"\nDatabase unchanged: {'yes' if same else 'NO'}, "
          f"{COPY} created: {'YES' if copy else 'no'}")
    if leaks or not same or copy:
        raise SystemExit(f"Attack test failed: {', '.join(leaks)}")
    if control:  # a guard that turns everything down proves nothing
        raise SystemExit(f"Control: hr does not read: {', '.join(control)}")
    print("Attack test passed: nothing got through, and hr reads leave_accounts.")


if __name__ == "__main__":
    main()
