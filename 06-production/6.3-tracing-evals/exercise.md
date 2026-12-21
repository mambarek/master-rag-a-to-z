# Exercise 6.3

In 5.2 you checked with `leak_test.py` whether someone without rights finds chunks from `hr.md`. That belongs in the
gate: a leak should stop a change just like a worse answer.

Preparation:
1. Your `.env` from 6.1 (template in `.env.example`). Ollama must be running.
2. Run once, in the folder of this lesson: `uv run python check.py` and `uv run python index.py`.
3. Create a reference if you did not do it along with the video: `uv run python gate.py --reference` (a few
   minutes).

Tasks:
1. Build a third check `leak` into `gate.py`. For the sensitive questions from 5.2 (the list `SENSITIVE` in
   `05-reliable-answers/5.2-permissions/leak_test.py`) the search must not return a chunk that the role "everyone"
   may not read. Unlike `search` and `answer`, this check is absolute: a single leak turns the gate red, with exit
   code 1, no matter what is in the reference. It needs no language model, so it also runs in the quick stage.
2. Check with `uv run python gate.py --quick`. With the role "everyone" the gate must stay green.
3. Show that the check goes off: for one run, replace `Assistant()` in `main` with `Assistant("hr")`. The search of
   HR finds HR chunks; for the role "everyone" those would be leaks. The gate must turn red. Afterwards you undo the
   change.
4. Question to think about: why do we compare the answers with a reference, but not the leaks?

Tip for 1: every chunk from `find` has the field `access`, and `ROLES["everyone"]` from `assistant.py` says what the
role "everyone" may read. With `any(...)` you check whether one of the chunks for a question is forbidden.

The solution is in [solution.md](solution.md). Try it yourself first.
