# Exercise 3.3

Check the judge. Pick ten answers from `example/judgements.jsonl` and grade them yourself, with the same two grades
as the judge:

- **correct** (1 to 5): Does every statement agree with the sources the assistant had?
- **complete** (1 to 5): Does it contain everything important from the reference answer?

Read every case with `show.py`, for example `uv run python show.py example/judgements.jsonl 3 12 22`.
Try not to look at the judge's grades first.

Write your grades into a file `hand-grades.jsonl`, one line per case:

```json
{"number": 3, "correct": 5, "complete": 3}
```

Then write a small script that compares your grades with those of the judge. How often does the judge differ from
you by two points or more? In which cases, and why?

The solution is in [solution.md](solution.md). Try it yourself first.
