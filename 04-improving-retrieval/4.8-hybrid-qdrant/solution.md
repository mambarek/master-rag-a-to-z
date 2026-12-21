# Solution 4.8

All runs go against the collection from `index.py` (47 chunks, 69 questions). The verdict is the same bootstrap as in
4.5 (10,000 draws), here for Hit@3 and MRR; "holds, narrowly" means that a limit lies closer than 0.005 to zero.

## Task 1: The constant k

```
uv run python solution.py k
```

```
                       Hit@1 Hit@3   MRR  Verdict Hit@3, MRR vs RRF k=60
RRF k=1                 0.86  0.96  0.91  may be chance     may be chance
RRF k=2                 0.84  0.96  0.89  may be chance     may be chance
RRF k=5                 0.84  0.96  0.89  holds             may be chance
RRF k=10                0.84  0.91  0.89  may be chance     holds, narrowly
RRF k=30                0.81  0.90  0.87  no difference     may be chance
RRF k=60                0.83  0.90  0.87
```

- The smaller k, the better on the whole: Hit@3 rises from 0.90 to 0.96, MRR from 0.87 to 0.91. Only two verdicts
  hold, though: k = 5 for Hit@3 and k = 10 for MRR, the latter narrowly. Everything else may be chance, k = 1 with
  the best numbers included.
- Why: with k = 1 a chunk on rank 1 adds 1/2 = 0.5, a chunk on rank 3 only 1/4 = 0.25, half as much. With k = 60 it
  is 1/61 ≈ 0.0164 and 1/63 ≈ 0.0159: almost the same. With a large k a clear first place in the dense search counts
  hardly more than a third place, and the many places of the BM25 list without a shared word mix in.
- I would not adopt k = 1 as a fixed value without checking: we have just chosen k on the same 69 questions, and here
  it is not even measurably better. For an honest number you need new questions (as with every value you tune on the
  test set, see lesson 4.3).

## Task 2: One setting at a time

```
uv run python solution.py settings
```

```
                       Hit@1 Hit@3   MRR  Verdict Hit@3, MRR vs Qdrant english
Qdrant english          0.80  0.84  0.84
no stemmer              0.77  0.83  0.82  may be chance     may be chance
no stop words           0.80  0.84  0.83  may be chance     may be chance
only avg_len 256        0.81  0.84  0.85  no difference     may be chance
stop words from 4.3     0.80  0.83  0.83  may be chance     may be chance
```

- The **stemmer** costs most: without it Hit@1 falls from 0.80 to 0.77 and MRR from 0.84 to 0.82. That may still be
  chance, but the taxi question shows what happens: it asks for the "receipt", the handbook writes "Submit receipts".
  With the stemmer both become "receipt", and "Claiming Expenses" is on rank 1. Without the stemmer it falls to
  rank 17.
- Without stop words, with `avg_len` 256 and with our list from 4.3 hardly anything changes. `avg_len` 256 even comes
  out a little better (MRR 0.85); that may be chance as well.
- "it": the IT question is on rank 2 with every setting. The English list removes "it" from the question and from
  the chunks, but "number", "call" and "emergency" carry the question. Our list from 4.3 keeps "it" and gains
  nothing here.
- So the standard values of Qdrant fit English texts, because they are made for English. With texts in another
  language that is different: there the English stemmer and the English stop words don't fit, and you check every
  one of these settings.
- `solution.py` creates the four vectors afterwards, measures and deletes them again.

## Task 3: RRF with weights

```
uv run python solution.py weights
```

```
                       Hit@1 Hit@3   MRR  Verdict Hit@3, MRR vs weighted 0.9 (4.3)
weighted 0.9 (4.3)      0.91  0.97  0.94
Qdrant RRF (k=2)        0.86  0.97  0.91  no difference     may be chance
RRF weights 0.9/0.1     0.91  0.97  0.94  no difference     may be chance
RRF weights 9/1         0.86  0.97  0.91  no difference     may be chance
```

- With 0.9 and 0.1, RRF reaches the numbers of the weighted fusion: 0.91, 0.97 and 0.94. With 9 and 1 it is back at
  Qdrant's RRF without weights. Better than the weighted fusion is neither; it is only no longer behind.
- 0.9 and 0.1 mean something different in RRF than in the weighted fusion. There they mix the scores that we brought
  to zero to one. In RRF they stretch the ranks: Qdrant divides the rank by the weight before it adds k. With 0.1 a
  rank in the BM25 list counts as if it were ten times further back, so only the very first BM25 hits still play a
  part, and the dense list decides. With 9 and 1 the ranks of the dense list shrink to a ninth: its first places lie
  close together, and BM25 decides between them again. That's why 0.9/0.1 and 9/1 give different results despite
  the same ratio.
- The rows that Qdrant computes change slightly when you create the collection again. In three runs, each after
  `index.py`, Qdrant's RRF had a Hit@3 of 0.96 or 0.97 and an MRR of 0.90 or 0.91, and RRF with 9/1 a Hit@1 of 0.84 or
  0.86. The reason are ties in the BM25 prefetch: chunks with exactly the same score. Which of them comes first,
  Qdrant settles when it creates the collection. Our rule (with equal scores the smaller number first) only orders
  the finished list; what the server orders in the prefetches does not reach it. The weighted fusion and RRF with
  0.9/0.1 stayed the same in all three runs.

## Task 4: Left on the train

```
uv run python solution.py train
```

```
Question: Left my phone on the train
bm25      1.   3.95  Training Leave (leave.md)
          2.   3.44  Two-Factor Sign-In (it.md)
+ forms   1.   6.87  Training Leave (leave.md)
          2.   3.81  Annual Review (learning.md)
m3        1.   0.08  Rail and Air (travel.md)
          2.   0.06  Two-Factor Sign-In (it.md)
```

- None of the three ways finds "Lost Devices" among the first two. With BM25 the section is on rank 34, with word
  forms on rank 38, with bge-m3 sparse on rank 14.
- BM25 puts "Training Leave" first because the English stemmer turns "training" into "train", the word from the
  question. `base()` does the same: `base("training", ...)` gives "train", and on top of that `base("left", ...)`
  gives "leave". So "Training Leave" now matches twice, and its score rises from 3.95 to 6.87. Word forms connect
  forms of a word, not meanings: "left" here is not the leave you take, and a train is no training.
- bge-m3 sparse puts "Rail and Air" first, where trains are actually meant; it is the right meaning of the word, but
  the wrong section.
- The reason why no keyword helps: the section says "Report a loss to IT immediately" and "IT locks the device
  remotely". The question shares no word with it: "phone" against "device", "left" against "loss". The dense search
  finds the section on rank 1, because it compares meanings. That is the strength that our hybrid search keeps
  with 90 per cent meaning.
