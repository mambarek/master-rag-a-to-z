# Exercise 4.10

The task runs in the lesson folder and needs neither Qdrant nor a language model: the context sentences are in
`contexts.jsonl`, and the search is BM25.

## Task: Does the context sentence help the keyword search too?

In 4.3 you built BM25 by hand, the classic keyword search. Contextual retrieval was proposed not only for the search
with vectors, but for BM25 as well: the context sentence brings words into the chunk that otherwise stand only in its
surroundings.

1. Build a ranking per question with the class `BM25` from `4.3-hybrid-search/bm25.py`, unchanged, over the search
   units of three variants: "structure 512 no header", "structure 512" and "S512 +hdr +ctx". The variants are built
   by `compare.build(name, texts, contexts)`, the context sentences are read by
   `context_sentences.read_contexts()`.
2. Evaluate the rankings with `compare.evaluate()` and print them with `compare.row()`. How far does BM25 lag behind
   the search with vectors from the video in MRR?
3. Does the header line help BM25? Does the context sentence? How sure is each verdict
   (`compare.verdict_line()`)?

Tip: load `bm25.py` through its path with `importlib.util.spec_from_file_location`. That way no second folder gets
into `sys.path`.

The solution is in `solution.md`, the code in `solution.py`.
