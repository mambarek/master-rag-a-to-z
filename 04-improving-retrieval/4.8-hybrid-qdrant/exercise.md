# Exercise 4.8

All tasks run in the lesson folder, against the Qdrant from 4.1 (`docker compose up -d` in the main folder of the
repository). Create the collection first: `uv run python index.py`. Task 4 also needs `uv run python forms.py index`
and `uv run python m3_sparse.py index`.

## Task 1: The constant k

In the video RRF with k = 60 lagged behind the dense search; with k = 1 it came closer.

1. Measure our `rrf` from 4.3 with k = 1, 2, 5, 10, 30 and 60 (BM25 by hand, as in 4.3).
2. How do Hit@3 and MRR change, and why? Work out how much a chunk on rank 1 and one on rank 3 add to the sum with
   k = 1 and with k = 60.
3. Would you adopt k = 1 as a new fixed value? Think about what we have just chosen k on.

## Task 2: One setting at a time

In the video the standard values made no measurable difference: they are made for English. Our options still
bundle three things: the stemmer, the stop words and the average length `avg_len`.

1. Change one of them at a time, the rest stays as in `OPTIONS`: no stemmer, no stop words, `avg_len` 256, and the
   stop word list of our BM25 from 4.3 instead of the English one.
2. Which change costs most? Check it with the question "What do I do with the taxi receipt?".
3. The English list removes "it", our list from 4.3 keeps it. Does that matter for "What number do I call to reach
   IT in an emergency?"?

Tip: Create one sparse vector per setting afterwards (`create_vector_name`, as in part 5) and ask with the same
options you stored with. You can delete the vectors again afterwards. Without a stemmer: `{"type": "none"}` under
`"stemmer"`. Your own stop words: `{"custom": [...]}` under `"stopwords"`; an empty list means none.

## Task 3: RRF with weights

Qdrant can weight RRF: `models.RrfQuery(rrf=models.Rrf(weights=[0.9, 0.1]))`; the first number applies to the first
prefetch.

1. Measure RRF with the weights 0.9 and 0.1, and with 9 and 1. Does it come close to the weighted fusion from 4.3?
2. Do 0.9 and 0.1 mean the same here as 0.9 and 0.1 in the weighted fusion?

Remember the ties from part 4: order points with the same score by their number, otherwise you measure something
different with every run.

## Task 4: Left on the train

Ask "Left my phone on the train" and look at the first two hits of each way: with BM25 (`bm25`), with word forms
(`bm25_forms`) and with bge-m3 sparse.

1. Which way finds the section on lost devices first?
2. What does `base()` make of the words in the question, and of "training" in the handbook? Why do the word forms
   make it worse here?
3. Where is the section with the dense search alone?

The solution is in [solution.md](solution.md). Try it yourself first.
