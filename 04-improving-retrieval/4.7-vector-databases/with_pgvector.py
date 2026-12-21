"""pgvector: vectors as a column in Postgres, searched with SQL.

Order: measure first (it fills the table), then index and filter.
"""
import os
import sys

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from data import load_data, load_model
from measure import HEADER, exact, ranks, row

QUESTION = "How long is the notice period?"
SEARCH = "SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT %s"  # <=>: cosine distance
NEAREST = ("SELECT source, text, 1 - (embedding <=> %(question)s) FROM chunks {where} "
           "ORDER BY embedding <=> %(question)s LIMIT 2")  # 1 - distance = similarity


def connect(*settings):
    """A new connection; settings such as SET only apply to it.

    We set them right at the start: from the sixth run on, psycopg prepares a query on the
    server, and in our test a later SET no longer had any effect on it.
    """
    load_dotenv()
    url = os.getenv("PG_URL", "postgresql://course:course@localhost:5433/course")
    con = psycopg.connect(url, autocommit=True)  # every command applies at once, no commit
    con.execute("CREATE EXTENSION IF NOT EXISTS vector")  # switch on pgvector
    register_vector(con)  # psycopg learns the type vector
    for command in settings:
        con.execute(command)
    return con


def fill(con, data):
    con.execute("DROP TABLE IF EXISTS chunks")  # start fresh, as in 4.1
    numbers = data.vectors.shape[1]  # 1024 for bge-m3
    con.execute("CREATE TABLE chunks (id integer PRIMARY KEY, source text, text text, "
                f"embedding vector({numbers}))")
    pairs = zip(data.chunks, data.vectors)
    rows = [(i, c.source, c.text, v) for i, (c, v) in enumerate(pairs)]  # id = position
    with con.cursor() as cur:
        cur.executemany("INSERT INTO chunks VALUES (%s, %s, %s, %s)", rows)


def search(con, data):
    """Per question all chunks, the nearest first; the id is the position of the chunk."""
    lists = []
    for question in data.question_vectors:
        rows = con.execute(SEARCH, (question, len(data.chunks))).fetchall()
        lists.append([r[0] for r in rows])
    return ranks(lists, data)


def scan(con, question):
    """From the plan of EXPLAIN, the line that says how Postgres reads the table."""
    plan = [r[0] for r in con.execute("EXPLAIN " + SEARCH, (question, 10))]
    return next(line for line in plan if "Scan" in line).split("(")[0].strip(" ->")


def measure():
    data = load_data()
    con = connect()
    fill(con, data)
    count = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"Table chunks: {count} rows with {data.vectors.shape[1]} numbers each")
    reference = ranks(exact(data), data)
    print(HEADER)
    print(row("exact (NumPy)", reference))
    print(row("pgvector exact", search(con, data), reference))


def index():
    data = load_data()
    con = connect()
    con.execute("CREATE INDEX IF NOT EXISTS chunks_hnsw ON chunks "
                "USING hnsw (embedding vector_cosine_ops)")  # HNSW for the cosine distance
    print(f"Planner free:    {scan(con, data.question_vectors[0])}")
    forced = connect("SET enable_seqscan = off")  # as a test: working through is forbidden
    print(f"Planner forced:  {scan(forced, data.question_vectors[0])}")
    reference = ranks(exact(data), data)
    print(HEADER)
    print(row("exact (NumPy)", reference))
    print(row("pgvector HNSW", search(forced, data), reference))


def show(rows):
    for source, text, similarity in rows:
        print(f"  {similarity:.3f}  {source:<14} {text[:52]}")


def filtered(without="hr.md"):
    question = load_model().encode_query(QUESTION, normalize_embeddings=True)
    con = connect()
    values = {"question": question, "without": without}
    print(QUESTION)
    print("without a filter")
    show(con.execute(NEAREST.format(where=""), values))
    print(f"without chunks from {without}")
    show(con.execute(NEAREST.format(where="WHERE source <> %(without)s"), values))


def main(argv=None):
    command = sys.argv[1:] if argv is None else argv
    if command[:1] == ["filter"]:
        filtered(*command[1:2])
    elif command == ["index"]:
        index()
    elif command in ([], ["measure"]):
        measure()
    else:
        sys.exit("Usage: uv run python with_pgvector.py measure | index | filter [source]")


if __name__ == "__main__":
    main()
