# Exercise 7.5

In the video the loop may take at most three steps. With the emergency number, the 199 already came in the second
step; the third step only found the same sentence again. What does the third step cost, and what does it bring? You
find out by setting the limit to two and measuring.

Preparation:
1. Qdrant is running (`docker compose up -d` in the main folder of the repository), your `.env` from 6.1 is there,
   Ollama is running with qwen3:8b.
2. Run once in the folder of this lesson: `uv run python check.py` and `uv run python index.py`.
3. One run over all 137 questions takes about 18 minutes with the loop on my computer, about 6 with the router.
   Let nothing else compute in the meantime, otherwise the times are off.

Tasks:
1. Add a variant `two` to `measure.py`: in `VARIANTS` and in `CODE`, with the same files as `multi_step`. In
   `answer_for`, `two` runs like `multi_step`, only with the limit 2. Do not change `multi_step.py` for this; set the
   limit in `answer_for` before the graph is built.
2. Measure the variant and compare it with the loop:
   ```bash
   uv run python measure.py run two
   uv run python measure.py compare multi_step two
   ```
   If you have not measured `multi_step` yet, measure it first with `uv run python measure.py run multi_step`. One
   run per variant is enough for a first look. Then look at: how many chains still pass, among the trial questions
   and among the new ones? How long does a question take on average, how many model calls does it need? And how often
   does the echo come?
3. Extra: in the video I said you would try out whether the order of the three ways alone changes anything. In
   `multi_step.py`, reverse the order in the `Literal` of the class `Classification`: `"none"`, `"multi_step"`,
   `"simple"`. Leave the prompt `CLASSIFY` as it is. Add a variant `reversed` that runs like `router`, measure it and
   compare it with `router`. How many handbook questions end up at `none` now? Afterwards, put the order back.
4. Something to think about: with the router, the answer to the first-day question has five sentences where two
   would do. It names the authenticator app twice and the access card at reception twice. Where do the repetitions
   come from, and at which point in the flow could they be prevented? What does that cost?

Tip on the limit: `after_step` reads `MAX_STEPS` from the module `multi_step` every time it is called. With
`import multi_step` you can set the value from outside in `answer_for`, for example `multi_step.MAX_STEPS = 2`. A
`from multi_step import MAX_STEPS` followed by `MAX_STEPS = 2` is not enough: that only changes your own name, not
the one in the module.

Tip on the name: `compare` reads all files that start with the name of the variant and a hyphen. If you call your
variant `multi_step-two`, for example, its runs also end up with `multi_step`. With `two` that does not happen.

Tip on the extra: `compare` only prints the table "kind × way" and the handbook questions at `none` if the second
variant is called `router`. Find the place in `compare` and add `reversed`.

Tip on the fingerprint: `measure.py` is part of the fingerprint. If you have changed it and then measure a variant
you had already measured once more, `compare` stops with "Different code states". Move the old runs into a subfolder
of `measurements/`, as the message says. In the extra, `multi_step.py` changes as well. The runs of `router` still
stay comparable, because `compare` only checks the code within one variant.

Tip on the single cases: `compare` only names the questions that changed or wobble. What a question asked and
answered on the way is in the runs themselves: in `measurements/two-1.jsonl` every question has a line with `way`,
`follow_ups`, `text`, `found` and `messages`.

The sample solution is in [solution.md](solution.md). Try it yourself first.
