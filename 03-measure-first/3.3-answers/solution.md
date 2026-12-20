# Solution 3.3

Code: [solution.py](solution.py), my hand grades: [solution-hand-grades.jsonl](solution-hand-grades.jsonl).
Run it in this folder, with your own grades as the argument:

```bash
uv run python solution.py hand-grades.jsonl
```

Without an argument, the script compares my hand grades with the judge. For each case, the larger of the two
differences counts (correct or complete). The number is the line in the test set, hence `judge[h["number"] - 1]`.

Result with my grades and `example/judgements.jsonl` (`qwen3:8b`, measured on 20 December 2026):

| No. | Question (short) | Hand | Judge | Why |
|---|---|---|---|---|
| 22 | park in Bristol | 4 / 2 | 2 / 1 | "No staff parking, so you cannot park there" is a sensible conclusion; the judge calls it a misinterpretation. |
| 46 | carry over training money | 5 / 1 | 2 / 1 | The search did not find the learning budget, so "That is not in the handbook" is correct by our rule. The judge claims the sources contain it. |
| 47 | conference ticket | 3 / 4 | 5 / 5 | "The team pays" is wrong: you pay from your own learning budget. The judge does not notice. |
| 55 | request leave | 5 / 5 | 4 / 2 | The answer is right and complete; the judge asks for details that are not in the reference answer at all. |
| 58 | two weeks off | 3 / 3 | 2 / 1 | The answer gives the right notice and then adds "That is not in the handbook". The judge misreads the question. |

Five of ten cases differ by two points or more. I did not draw the cases at random but picked conspicuous ones; with
a random sample there would be fewer. Two more cases are worth reading even though the grades are close: in 62 and
43 (form F-31), the reasoning claims the answer mentions "six weeks in advance", which it does not. Still, the
result shows: a small model as judge gives useful averages, but you have to read single judgements.

What you can do about it:

- Sharpen the task after reading such cases, and compare with your hand grades again afterwards.
- Use a stronger model as judge than for the assistant.
- With differences between two runs, do not only compare the mean, but count which judgements changed, as in
  `compare.py`.
