# Solution 4.11

All runs with the eight laws and the 64 questions from 4.9, with the provisions from 4.10 ("structure 512") and with
the included HyDE passages from `rewrites.jsonl`. The search is BM25 only, without chance: the numbers are the same on
every computer. The verdict is the same bootstrap as in 4.5.

## The code

```
uv run python solution.py
```

- `best_score()` takes per question the highest BM25 score without a rewrite. It measures how well the best chunk fits
  the question. If it is low, BM25 found hardly any shared words: the search is unsure.
- `thresholds()` sets three thresholds with `numpy.quantile`: a quarter, half and three quarters of the questions lie
  below them.
- `cascade()` takes per question the ranking with HyDE if the question lies below the threshold, otherwise the one
  without a rewrite. Both rankings come from `compare.WAYS`, so exactly from the ways "BM25" and "BM25 HyDE" in the
  video.
- `lines()` evaluates every cascade with the same delivery rule as in the video and compares the MRR with the
  bootstrap: against "no rewrite" and against "HyDE always". The column "Calls" counts how often the language model
  would have to write a HyDE passage.
- `gain_per_quarter()` splits the questions at the same thresholds into four quarters, the most unsure first, and
  computes per quarter by how much the MRR rises or falls with HyDE.

## Result

```
Way                Calls   MRR  vs no rewrite          vs always
BM25 no rewrite        0  0.48                         -0.04 may be chance
cascade 25%           16  0.53  +0.05 holds            +0.01 may be chance
cascade 50%           32  0.53  +0.05 may be chance    +0.02 may be chance
cascade 75%           48  0.53  +0.06 may be chance    +0.02 may be chance
HyDE always           64  0.52  +0.04 may be chance
MRR gain from HyDE per quarter, most unsure first: +0.20 +0.01 +0.01 -0.07
```

## Answers

**How many calls do you need for the largest part of the gain?** A quarter is enough. HyDE for every question raises
the MRR from 0.48 to 0.52 and costs 64 calls, and we could not show that this is more than chance. The cascade with a
quarter of the calls (16) reaches 0.53, a little more than "HyDE always", and against "no rewrite" this gain holds.
Half (32) and three quarters (48) of the calls bring hardly anything more. That the same +0.05 at 50% may be chance is
no contradiction: the larger cascade changes more questions, in both directions, and so the gain is less certain.
For the waiting time this means: a HyDE passage takes about 8 seconds here. With the cascade at 25%, a question waits
about 2 seconds on average instead of 8.

**Do the unsure questions gain more than the sure ones?** Yes, by far. In the most unsure quarter the MRR rises by
0.20, in the two middle quarters by only 0.01 each, and in the surest quarter it even falls by 0.07. Almost the whole
gain of HyDE comes from one quarter of the questions. One guess at the reason: where BM25 has already found a chunk
with many shared words, the HyDE passage mainly brings further words along, and they push other chunks forward. Keep
in mind: every quarter has only 16 questions.

**What you take away:** An average over all questions can hide a strong effect in one group. In the video we could not
show that HyDE helps the keyword search; here we see that it helps a lot where the search is unsure and harms where it
is sure. And an expensive rewrite need not run for every question: a cheap signal from the search itself, here the
best BM25 score, already tells well where it pays off. But we chose the threshold on the same 64 questions we measure
on; the result is therefore rather too favourable. A BM25 score also depends on your documents and on the length of
the question, so the number does not carry over. In a project you choose the threshold on other questions and then
check it on the test set. If you want to go on: try the same with the dense search, with the highest cosine without a
rewrite as the signal. Does HyDE help the unsure questions more there, too?
