# Solution 3.1

Code: [solution.py](solution.py). Run it in this folder:

```bash
uv run python solution.py suggestions.jsonl
uv run python solution.py
```

`words` collects all words of at least four letters as a set, in lower case with `casefold`. The intersection `&`
with the words of the source, divided by the number of words in the question, gives the share.

For the suggestions for the whole handbook, the check flags 30 of 90 questions, one in three. In the test set it
found a question that was entered as "rephrased" but took 80 percent of its words from the source ("I clicked a link
in a suspicious email. What now?"). It is now in the test set as "direct".

Three warnings remain in the test set, and I kept all three after reading them:

| Line | Question | Share | Why it stays "rephrased" |
|---|---|---|---|
| 14 | How many days a year can I work from another EU country? | 71% | "work from" and "country" are everyday words; the key term "working days" is not in the question. |
| 27 | Can I travel first class on a five-hour train journey? | 71% | There is no other word for "first class", and the question asks about a concrete case. |
| 47 | Who pays for the conference ticket? | 67% | Only three words count, two of them are in the source. |

The limit is a rule of thumb. Very short questions reach 67 percent quickly, because only three words count. A
warning therefore means: take a look, not delete automatically.
