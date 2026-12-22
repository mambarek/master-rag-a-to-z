# Exercise 8.1

In the video the rewrite prompt has two fields: first `topic`, then `question`. The field `topic` is there for
follow-up questions whose topic is not in the message itself, for example when form F-17 was only mentioned in the
answer (`f09`). So is the second field really worth it? You find out by leaving it out and measuring on all
follow-up questions.

Preparation:
1. Qdrant is running (`docker compose up -d` in the main folder of the repository), your `.env` from 6.1 is there,
   Ollama is running with qwen3:8b.
2. Run once in the folder of this lesson: `uv run python check.py` and `uv run python index.py`.
3. One run over the 52 follow-up questions takes about 3 minutes with `rewrite` on my computer. Let nothing else
   compute in the meantime, otherwise the times are off.

Tasks:
1. Write a function `question_only(assistant, message, history, trace)` in `measure.py`. It works like `standalone`
   in `conversation.py`, but with a prompt without `topic` and a class `QuestionOnly` that only has the field
   `question`. Take exactly this prompt, so that your numbers can be compared with mine:
   ```text
   You get the history of a conversation about the handbook of Northwind Ltd and a new message.
   question: the new message as a complete question that can be understood without the history. If it lacks the topic, take it from the history. Do not answer it.
   ```
   These are exactly two lines. In the code you split them with a backslash at the end of the line, as in
   `conversation.py`.
2. Add a variant `question_only`: in `VARIANTS`, in `CODE` (with the same files as `rewrite`) and in `texts`, where
   it uses your function instead of `standalone`. `conversation.py` stays unchanged.
3. Measure both variants and compare them:
   ```bash
   uv run python measure.py run rewrite
   uv run python measure.py run question_only
   uv run python measure.py compare rewrite question_only
   ```
   One run per variant is enough for a first look, because in my measurement the three runs of each variant came
   out the same, case by case. Then look at: how many follow-up questions with a reference pass `unique`, among the
   trial cases and among the new ones? What becomes of the case with form F-17 (`f09`)? And do the topic switches
   stay untouched?
4. Question to think about: the field `topic` costs a few more words with every rewrite, which the model has to
   write. How would you decide whether it stays? And why is it not enough to look only at the total?

Tip on the fingerprint: `measure.py` is part of the shared fingerprint of all variants. As soon as you change it,
the old runs no longer match the new ones, and `compare` stops with "Different in the runs: shared". Move the old
runs into a subfolder of `measurements/`, for example `measurements/before/`, and measure `rewrite` again. That is
why `run rewrite` is in the commands above.

Tip on the span: give your function a span with the name `rewrite`, as in `standalone`. `measure.py` counts model
calls by the names of the spans. That way your call counts too, and the costs of both variants can be compared.

Tip on reading: `compare` only names the cases that got better or worse. How a follow-up question was understood is
in the runs themselves: in `measurements/question_only-1.jsonl` every case has a line with `standalone`, `text` and
`found`.

The sample solution is in [solution.md](solution.md). Try it yourself first.
