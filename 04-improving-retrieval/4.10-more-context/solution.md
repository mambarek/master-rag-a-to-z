# Solution 4.10

All runs use the eight laws and the 64 questions from 4.9, with the included context sentences from
`contexts.jsonl`. The columns are the same as in the video: MRR, B2100 (evidence sentence within the budget of 2,100
tokens), N1100 and N2100 (evidence sentence with the sentence before and after it in one piece), Tok@3 (tokens of the
first three hits). The verdict is the same bootstrap as in 4.5. BM25 has no randomness: the numbers are the same on
every computer.

## The code

```
uv run python solution.py
```

- `load_bm25()` loads `4.3-hybrid-search/bm25.py` through its path (`importlib.util.spec_from_file_location`). The
  class stays unchanged, and no second folder gets into `sys.path`. That matters here: both folders have a file
  `solution.py`. If both were in `sys.path`, the order would decide which one Python loads.
- `rankings_bm25()` builds one BM25 index per variant over the texts of the search units, exactly what gets the
  vector in Qdrant: without a header line, with a header line, with a header line and a context sentence. Every
  question gets a complete ranking; with the same score the smaller number comes first, as in Qdrant.
- The evaluation uses `compare.evaluate()`, so the same delivery rule as in the video. Only the search is different.

## Result

```
Variant                     Units avg tok   MRR  B2100  N1100  N2100  Tok@3
BM25 S512 no header           178     275  0.48   0.64   0.55   0.62    962
BM25 structure 512            178     294  0.48   0.62   0.53   0.61  1,038
BM25 S512 +hdr +ctx           178     356  0.52   0.66   0.53   0.64  1,257
BM25 structure 512 vs BM25 S512 no header: MRR ±0.00, may be chance (+9/−16)
BM25 S512 +hdr +ctx vs BM25 structure 512: MRR +0.04, may be chance (+20/−12)
```

## Answers

**How far does BM25 lag behind the search with vectors?** A long way. Structure 512 reaches an MRR of 0.71 with
vectors and 0.48 with BM25. Within the budget BM25 finds the evidence sentence for 62% of the questions, the vectors
for 88%. The reason is already in 4.3: our questions are everyday language ("For how many weeks can I get statutory
sick pay?"), while the law says "an amount equal to 28 times the weekly rate". BM25 only counts the same words.

**Does the header line help BM25?** We could not show any benefit. The MRR stays at 0.48, and look at the brackets:
9 questions get better, 16 get worse. With vectors the header line brought +0.05, which may also be chance. Why
BM25 gains little: the words of the header line, such as the name of the law and of the part, stand in many chunks of
the same law. BM25 gives such words little weight, they hardly tell the chunks apart. Only the title of the section
is different for each chunk.

**Does the context sentence help?** The MRR rises by 0.04, but the verdict says it may be chance: 20 questions get
better, 12 get worse. Within the budget little changes (B2100 from 0.62 to 0.66, N2100 from 0.61 to 0.64). For
practice that means: the context sentence brings BM25 new words, but with our questions not enough to close the gap
to the search with vectors.

**What you take away:** A mean says little on its own. With the header line the mean does not move at all, and still
more questions lose than win. Always count how many questions win and how many lose. And: contextual retrieval was
proposed for the search with vectors and BM25 together, joined by a fusion as in 4.3. If you want to go further:
join both rankings with the fusion from 4.3 and measure whether the context sentence brings more in the fusion than
alone.
