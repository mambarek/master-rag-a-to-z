"""Solution to task 3: only chunks from allowed sources, in Postgres and in Chroma.

Once before: uv run python with_pgvector.py measure, uv run python with_chroma.py measure.
Usage: uv run python solution.py leave.md work.md
"""
import sys

import with_chroma
import with_pgvector
from data import load_model

QUESTION = "How long is the notice period?"


def in_postgres(con, question, sources, k=3):
    """= ANY: the source is in the list; psycopg turns the Python list into an array."""
    sql = ("SELECT source, 1 - (embedding <=> %(question)s) FROM chunks "
           "WHERE source = ANY(%(sources)s) "
           "ORDER BY embedding <=> %(question)s LIMIT %(k)s")
    return con.execute(sql, {"question": question, "sources": sources, "k": k}).fetchall()


def in_chroma(collection, question, sources, k=3):
    """$in: the source is in the list; Chroma returns distances, so 1 - distance."""
    answer = collection.query(query_embeddings=[question], n_results=k,
                              where={"source": {"$in": sources}})
    metas, distances = answer["metadatas"][0], answer["distances"][0]
    return [(m["source"], 1 - d) for m, d in zip(metas, distances)]


def main(argv=None):
    sources = (sys.argv[1:] if argv is None else argv) or ["leave.md", "work.md"]
    question = load_model().encode_query(QUESTION, normalize_embeddings=True)
    with with_pgvector.connect() as con:
        pg = in_postgres(con, question, sources)
    collection = with_chroma.connect().get_collection(with_chroma.NAME)
    ch = in_chroma(collection, question, sources)
    print(f"{QUESTION} (allowed: {', '.join(sources)})")
    print(f"  {'Postgres':<27}  Chroma")
    for (s1, a1), (s2, a2) in zip(pg, ch):
        print(f"  {a1:.3f}  {s1:<20}  {a2:.3f}  {s2}")


if __name__ == "__main__":
    main()
