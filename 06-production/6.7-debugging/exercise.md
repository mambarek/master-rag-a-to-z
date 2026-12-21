# Exercise 6.7

In the video you read some of the cases that did not pass. You now read three more yourself: where does the first
error lie in each case, and which change would repair not just this one case?

Preparation:
1. Your `.env` from 6.1 (template in `.env.example`), Ollama with qwen3:8b as in the video.
2. All commands run in the folder of this lesson.
3. The state as at the end of part 5: the corrected test set (`cp correction/test_set.jsonl test_set.jsonl`) and
   `assistant.py` without the change from part 6 (`git checkout -- assistant.py`). Then the numbers and figures of
   the solution apply.

Tasks:
1. Save the reference and a run in one pass: `uv run python gate.py --reference --run run_before.json` (about three
   minutes). After every change to the test set you need a new reference; an old one no longer fits. If you followed
   part 5 and have changed nothing since, you already have both. Then
   `uv run python debugging.py --all run_before.json`.
2. Take three cases from the table that were not read in the video, for example questions 5, 51 and 67. If one of
   them does not fail for you, take another one. Check each one on its own: `uv run python debugging.py 5`.
3. For each case, find the layer with the first error. To do so, read the answer, the evidence and the source in the
   handbook. Does what the code says match what you read? Is the test perhaps too strict?
4. For each case, suggest a change that hits a whole group of cases, not just this one.
5. Try one of them, for example a changed line in `RULES` in `assistant.py`. Measure it with
   `uv run python gate.py --run run_after.json` and compare:
   `uv run python gate.py --compare run_before.json run_after.json`.
6. A question to think about: which questions get better, which get worse? What does the change cost in length and
   time, and would you keep it?

Afterwards, undo the change to `assistant.py`.

Tip for 5: without a change, the same run gives us the same answers word for word. But every change to the prompt
also moves questions that have nothing to do with it. A single question that flips is therefore no proof yet. Read
the answers of the questions that change, and also look at the questions that stay "same": a question that failed
before and now answers wrongly instead of saying "That is not in the handbook." does not count as worse in `--compare`.

The solution is in [solution.md](solution.md). Try it yourself first.
