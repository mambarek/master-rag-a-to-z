# Exercise 4.7

All tasks run in the lesson folder. You get the packages with `uv sync --extra vector-databases`. Only task 3 needs
Postgres: start it in this folder with `docker compose up -d`.

## Task 1: IVF with eight lists

In the video IVF had four lists. With two of them Hit@1 was at 0.86, the verdict said "holds", and five questions
lost their chunk completely. What happens with eight lists?

1. Split the 47 chunks into eight lists and search 1, 2, 3, 4 and 8 of them, one after the other.
2. How many questions lose their chunk each time (column `missing`), and what does the verdict say?
3. In some rows `missing` and the verdict do not seem to fit together. Why?

Tip: `uv run python with_faiss.py --lists 8 --nprobe 1 2 3 4 8`. You know the warning from FAISS about too few
training points from the video. How k-means splits the lists can turn out a little differently for you; then your
numbers differ as well.

## Task 2: Tuning HNSW to a recall of 99%

In the video HNSW reached a Recall@10 of 97.7% with `efSearch 32` and 99.8% with `efSearch 64`.

1. Find the smallest `efSearch` with which the Recall@10 on the 100,000 generated vectors reaches at least 99%.
   Steps of eight are enough.
2. How much faster than the exact search is it then?

Tip: `uv run python speed.py hnsw --values 40 48 56` builds the graph once and measures all three values. Building
takes a few seconds; your times depend on your computer, the recall does not.

## Task 3: Only allowed sources

In the video a filter left out every chunk from `hr.md`. In a real assistant it is usually the other way round:
whoever asks may only see certain sources, everything else is locked.

1. Write a query for Postgres that searches only chunks from a list of allowed sources, for example `leave.md` and
   `work.md`, and returns the three most similar ones to the question from the video.
2. Do the same in Chroma.
3. Compare: do both return the same chunks with the same similarity?

Tip: In SQL, `source = ANY(%(sources)s)` checks whether the source is in a list; psycopg turns a Python list into an
array. Don't write the sources into the SQL text yourself; pass them as a parameter, as in the video. In Chroma the
matching filter is `{"source": {"$in": [...]}}`. The table `chunks` and the collection `handbook` are created by
`with_pgvector.py measure` and `with_chroma.py measure`.

## Task 4: Chroma without cosine

Without a setting Chroma uses l2, the squared distance in space. What does that change for our vectors?

1. In `with_chroma.py`, in the function `fill`, change the value `"cosine"` to `"l2"` and run
   `uv run python with_chroma.py measure`.
2. Do the ranks change? And how is the distance in the last line related to the one from the video?
3. Afterwards set `"cosine"` again and run `measure` once more.

Tip: All our vectors have length one (2.2). The last line still computes "1 - similarity"; with l2 it no longer
holds, and that is exactly the hint.

The solution is in [solution.md](solution.md). Try it yourself first.
