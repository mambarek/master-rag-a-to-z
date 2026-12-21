# Solution 4.7

## Task 1: IVF with eight lists

```
uv run python with_faiss.py --lists 8 --nprobe 1 2 3 4 8
```

My result (69 questions, the warning from FAISS comes first):

```
Search             Hit@1   MRR missing    same  Verdict on Hit@1
exact (NumPy)       0.91  0.94       0
FAISS Flat          0.91  0.94       0   69/69  no difference
FAISS HNSW          0.91  0.94       0   69/69  no difference
IVF 1 of 8 lists    0.75  0.76      16   52/69  -0.26 to -0.07 holds
IVF 2 of 8 lists    0.87  0.88       6   62/69  -0.10 to +0.00 may be chance
IVF 3 of 8 lists    0.88  0.90       3   63/69  -0.07 to +0.00 may be chance
IVF 4 of 8 lists    0.91  0.94       0   68/69  no difference
IVF 8 of 8 lists    0.91  0.94       0   69/69  no difference
```

| Lists searched | missing | Verdict on Hit@1 |
|---|---|---|
| 1 of 8 | 16 | holds: measurably worse |
| 2 of 8 | 6 | may be chance, range from -0.10 to +0.00 |
| 3 of 8 | 3 | may be chance, range from -0.07 to +0.00 |
| 4 of 8 | 0 | no difference, but one question on another rank |
| 8 of 8 | 0 | no difference, this is the exact search |

With one list the search loses measurably. With two and with three the verdict says "may be chance". That does not
mean "just as good": the range lies almost entirely below zero, and six or three questions don't find their chunk at
all.

Why `missing` and the verdict don't seem to fit: the header says it, the verdict only checks Hit@1, question by
question. With three lists, three questions lose their chunk. Two of them ("I've lost my pass for the door, what
now?" and "F-31?") had it on rank 1 with the exact search; that costs Hit@1. The third ("What is form F-31 for?") had
it on rank 2, so its Hit@1 does not change, but the MRR does. If your assistant fetches five chunks for the language
model, a chunk is missing for these questions that the exact search would have delivered. That's why `missing` and
the MRR always count as well, not only the verdict.

With four lists no chunk is missing, and still only 68 of 69 questions are on the same rank. "What's the latest I can
get to the office?" moves from rank 19 to rank 17: two chunks that stood in front of the correct one are in lists IVF
does not search. Missing chunks can even move a correct one up. Hit@1 does not change, so the verdict is "no
difference".

With eight lists each list is smaller than with four, so IVF needs more of them for a similar result. With 47 chunks
this only shows the principle; with large amounts of data you measure it with `speed.py`, as in part 4. If k-means
splits the lists differently for you, your numbers are different; the relationship stays.

## Task 2: Tuning HNSW to a recall of 99%

```
uv run python speed.py hnsw --values 40 48 56
```

My result:

```
100,000 vectors, generated automatically, 410 MB
exact               Recall@10 100.0%   12.46 ms per question
HNSW built in 8.8 s (M 32, efConstruction 64)
HNSW efSearch 40    Recall@10  98.8%    0.26 ms per question
HNSW efSearch 48    Recall@10  99.2%    0.30 ms per question
HNSW efSearch 56    Recall@10  99.6%    0.33 ms per question
```

The smallest value in steps of eight is `efSearch 48` with a Recall@10 of 99.2%; 40 just misses with 98.8%. The
search then takes 0.30 ms instead of 12.46 ms, so it is about 40 times as fast as the exact search. Your recall is the
same, because the vectors are generated with the same seed every time. The times depend on your computer and vary
from run to run (in my other runs the exact search took between 9.7 and 12.5 ms); the ratio is what counts.

Remember: the value holds for these data. With real embeddings you measure it again on your own vectors.

## Task 3: Only allowed sources

The solution is in [solution.py](solution.py). Postgres must be running (`docker compose up -d` in this folder), and
the table and the collection from the video must exist:

```
uv run python with_pgvector.py measure
uv run python with_chroma.py measure
uv run python solution.py leave.md work.md
```

My result:

```
How long is the notice period? (allowed: leave.md, work.md)
  Postgres                     Chroma
  0.543  leave.md              0.543  leave.md
  0.536  leave.md              0.536  leave.md
  0.535  leave.md              0.535  leave.md
```

The query in Postgres:

```sql
SELECT source, 1 - (embedding <=> %(question)s) FROM chunks
WHERE source = ANY(%(sources)s) ORDER BY embedding <=> %(question)s LIMIT %(k)s
```

The filter in Chroma:

```python
collection.query(query_embeddings=[question], n_results=k, where={"source": {"$in": sources}})
```

Both return the same three chunks with the same similarity. The chunks from `hr.md` with the real answer don't
appear, because that source is not in the list. What matters is where the filter sits: in the query itself. If you
first fetch the three most similar chunks and then throw away the locked ones in Python, nothing is left here: all
three come from `hr.md`. The first allowed chunk only comes on rank 6. How a permission filter looks in the assistant
and how you check that nothing slips through is shown in lesson 5.2.

## Task 4: Chroma without cosine

With `"l2"` instead of `"cosine"` in `fill`, `uv run python with_chroma.py measure` shows for me:

```
Collection handbook: 47 entries in the folder chroma_data
Search             Hit@1   MRR missing    same  Verdict on Hit@1
exact (NumPy)       0.91  0.94       0
Chroma              0.91  0.94       0   69/69  no difference
Question 1, first chunk: distance 0.5232 = 1 - similarity 0.7384
```

The ranks stay the same for all 69 questions. The distance of 0.5232 is exactly twice as large as with cosine
(0.2616), and the equation in the last line no longer holds. The reason: for vectors of length one, the squared
distance in space equals 2 − 2 · cosine, which is twice the cosine distance. A smaller distance means a larger
similarity, so the order does not change.

l2 becomes dangerous in two places. First, with vectors that are not brought to length one; not every model and not
every server does that. Then l2 can put other chunks in front than cosine. Second, with a fixed threshold: whoever
says "only chunks with a distance below 0.4" gets very different hits with l2. That's why we set cosine explicitly.
Don't forget to set `"cosine"` again and to run `measure` once more.
