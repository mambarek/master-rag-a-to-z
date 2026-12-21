# Exercise 7.4

In the video CRAG has two attempts at a rescue: first the wider look at the first ten, then the new question. Which
step brings what? You find out by leaving one out and measuring.

Preparation:
1. Qdrant is running (`docker compose up -d` in the main folder of the repository), your `.env` from 6.1 is there,
   Ollama is running with qwen3:8b.
2. Run once in the folder of this lesson: `uv run python check.py` and `uv run python index.py`.
3. One run over all 101 questions takes about 5 minutes with CRAG. Let nothing else compute in the meantime,
   otherwise the times are off.

Tasks:
1. Copy `graph.py` to `graph_narrow.py` and take out the node `wider`: if the first three do not fit, it goes from
   `grade` straight to `rephrase`. For that, change the nodes, the edges and the route function `after_grade`
   together with its list of targets. Whether the graph is right is shown by
   `uv run python graph_narrow.py --mermaid`.
2. Add a variant `narrow` to `measure.py`: in `CODE`, in `find_for` and in the `choices` of `run`.
3. Measure both variants and compare them:
   ```bash
   uv run python measure.py run hand
   uv run python measure.py run narrow
   uv run python measure.py compare hand narrow
   ```
   If you have already measured `hand` and have not changed `assistant.py` and `crag.py` since, you can leave out the
   first command. For us all runs of a variant were the same, one run per variant is enough for a first look. Then
   look at: how many of the known misses does the search still find? How often does the way `new` run now, and does
   it rescue a question? How long does a question take on average?
4. Extra: when rephrasing, the model might copy the question unchanged, character for character. Then the second
   search would bring nothing, it would find the same as the first. In `graph.py`, in `after_rephrase`, build in a
   condition that goes straight to the fallback in this case. Let `measure.py` also print the sum of the model calls
   per run when comparing. Then measure `graph` anew and compare with `hand`: how much does that save, and is it
   worth it?
5. Something to think about: "Is my Railcard reimbursed?" has no answer in the handbook. Without CRAG the assistant
   says so, with CRAG it answers with a sentence from the handbook that does not answer the question. Why is that, and
   which step in the flow could prevent it? The messages and sources of this question are in your run `hand` in
   `measurements/`.

Tip on the name: `compare` reads all files that start with the name of the variant and a hyphen. If you call your
variant `hand-narrow`, for example, its runs also end up with `hand`. With `narrow` that does not happen.

Tip on the single cases: `compare` only names the questions that got worse or wobble. Which way a question took and
what it answered is in the runs themselves: in `measurements/narrow-1.jsonl` every question has a line with `way`,
`text`, `found` and `messages`. Search there for `"way": "new"`, for example, and compare with the same question in
your run `hand`.

Tip on the extra: `graph.py` has changed, and so has its fingerprint. If you have already measured `graph`, `compare`
stops with "Different code states". Move the old runs into a subfolder of `measurements/`, as the message says.

Tip on the sum: every entry of a run has the field `calls`. A small function that adds them up per run, and a line in
`compare` that prints the result, are enough.

The sample solution is in [solution.md](solution.md). Try it yourself first.
