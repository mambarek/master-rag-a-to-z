# Solution 3.4

Code: [solution.py](solution.py). It has the same header as `with_ragas.py`, so it runs in the same environment.
Start it in this folder:

```bash
uv run solution.py
```

`own_examples` replaces the examples of both Faithfulness prompts with our own, written in the style of the handbook:
`SPLIT_EXAMPLES` for splitting an answer into statements, `CHECK_EXAMPLES` for checking statements against a
context. The rules in them are invented (a bike lease, a staff gym, a canteen) and appear neither in the handbook
nor in the test set. Both prompts get an example for "That is not in the handbook.": the split turns it into "The
handbook sections given say nothing about a staff gym.", and the check marks that statement as supported. The check
example also has two statements that are not supported, net instead of gross salary and an approval by the team
lead that the context does not mention. `faithfulness` measures all 74 answers without citation
numbers, as `with_ragas.py` does, with Faithfulness only. At the end `print_changed` from `side_by_side.py` compares
case by case with `example/ragas.jsonl`, to two decimal places.

Result (`qwen3:8b`, measured on 20 December 2026, five and a half minutes):

```text
 1 direct     1.0
 2 direct     1.0
 3 rephrased  1.0
…
74 everyday   1.0

Example run (ragas examples) against our own examples:
faithfulness: mean 0.75 -> 0.89
higher: 16 (no. 9 10 15 22 23 29 39 46 50 52 53 54 58 60 63 65)
lower: 6 (no. 28 32 34 56 59 67)
same: 52
```

The mean rises by 0.14. That looks like a clear win. Case by case it is not:

| Changed | Cases | Answer | Direction |
|---|---|---|---|
| higher | 9 10 15 52 53 54 65 | "That is not in the handbook." | as intended by our example |
| higher | 22 23 29 46 50 60 | right (judge or hand 4 or 5) | right |
| higher | 58 | partly right (hand 3) | 0 to 0.5, fair |
| higher | 39 63 | wrong (hand 1) | wrong |
| lower | 28 32 34 56 59 67 | right (judge 5) | wrong |

Read two of them with `show.py`. Case 39: "I start on 1 July. How many days of annual leave do I get in my first
year?" The assistant says 30 days; the handbook gives one twelfth for each full month, so 15. With the ragas examples
Faithfulness was 0.0, now it is 1.0. Case 32: "You have four weeks to submit your receipts." The context says exactly
that. Before 1.0, now 0.5.

Against the ten hand grades from 3.3 (fine means correct from 4, for ragas from 0.7) both runs agree with the hand in
8 of 10 cases. But not in the same ones: our examples fix 22 and 46 and break 39 and 63. These are the only two wrong
answers among the ten, and both now pass as faithful. The same count hides that the errors moved to the dangerous
side: a judge that lets a wrong answer through does more harm than one that is too strict with a right one.

The seven "not in the handbook" answers are a question of what you want to measure. Faithful to the context they are:
the sections given really say nothing about it. Helpful they are not always: in 15 and 65 the search missed the right
section. Context Recall shows that, Faithfulness cannot.

Would I keep these examples? Not as they are. Our check example already has an approval the context does not
mention, with the verdict 0, and still case 63 ("Accounts pays for your office chair") now passes. A next attempt
would add the pattern of case 39: a statement that takes a figure from the context but applies the general rule
where an exception holds, with the verdict 0. Then measure again and look at the changed cases.

What you learn from this:

- A better mean does not mean better single judgements. Only the cases that changed show whether a change helps.
- Examples teach the judge more than you intend. Ours were meant to settle "That is not in the handbook." and made
  the small judge more lenient in general.
- As in 3.3: every change to the judge also moves judgements that were right before. Check them against your hand
  grades, and look at which cases changed, not only how many agree.
