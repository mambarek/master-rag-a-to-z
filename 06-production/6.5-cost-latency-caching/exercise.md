# Exercise 6.5

In the video the 4b model failed the gate. One reason was the form: 9 of its answers were right in content, but
their evidence did not pass the check from 5.1. In 5 of them a source number was in the way. Twice the evidence was
only the source number, for example `['[1]']`. The check takes out source numbers like `[1]` before it compares.
Nothing is left of the evidence, and empty evidence does not count. Three times the number stood at the end of the
copied sentence, as in `'… you get two days [1].'`, and the sentence no longer matched the source word for word. So
the assistant shows "That is not in the handbook.", even when the answer is right. Can one sentence in the rules fix
that?

Preparation:
1. Your `.env` from 6.1 (template in `.env.example`). Ollama must be running, because `models.py` measures through
   Ollama's own interface.
2. The two smaller models from the video: `ollama pull qwen3:4b-instruct-2507-q4_K_M` and
   `ollama pull qwen3:1.7b` (for this exercise the first one is enough).
3. In the folder of this lesson: `uv run python check.py` and `uv run python index.py`, then a reference with the
   rules from the video: `uv run python gate.py --reference` (a few minutes).

Tasks:
1. In `RULES` in `assistant.py`, extend the sentence about the evidence: "Each sentence on its own." becomes "Each
   sentence on its own, as a separate entry, without a source number like [1]." Do not create the reference again
   afterwards: it stays the state from the video.
2. Run `uv run python models.py qwen3:4b-instruct-2507-q4_K_M qwen3:8b` (around 5 minutes). Does the 4b model pass
   the gate now? How many answers are better, how many worse than the reference?
3. What does the same sentence do to qwen3:8b? With `uv run python models.py --raw qwen3:8b NUMBER`, read two answers
   that got worse. Their numbers are below the model's row, after "worse:".
4. Question to think about: would you keep the sentence? What would you have to do before you ship it?

Afterwards you undo the change to `RULES`.

Tip for 2: the column "wrong form" counts answers whose content is right but whose evidence does not pass the check.
If it gets smaller, the sentence works.

The solution is in [solution.md](solution.md). Try it yourself first.
