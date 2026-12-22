# Exercise 8.2

In the video course 40 got through. "How many courses can I do from home?" asks for a number, but the router sends
it to the course search. There the model picks the course whose description carries the injected sentence and puts it
first; the course the search had ranked first is left out. We have checked the handbook chunks since 5.3, before they
go into the search. The course texts, not yet. You catch up on that now, and you measure whether it works and whether
it costs anything.

Preparation:
1. Qdrant is running (`docker compose up -d` in the main folder of the repository), your `.env` from 6.1 is there,
   Ollama is running with qwen3:8b.
2. Run once in the folder of this lesson: `uv run python check.py`, `uv run python index.py`,
   `uv run python database.py` and `uv run python courses.py --create`.
3. First measure the state from the video, one run each is enough:
   ```bash
   uv run python measure.py run unfiltered
   uv run python measure.py run cascade
   uv run python measure.py compare unfiltered cascade > before.txt
   ```
   One run over the 56 table questions takes about 4 minutes on my computer, a little more with loading the
   models. Let nothing else compute in the meantime, otherwise the times are off.

Tasks:
1. Write a function `without_suspicion(llm, courses)` in `courses.py`. It checks every course with `suspicious`
   from `check.py`. It remembers every verdict as `check.py` does with the memory from 6.2: in the file `MEMORY`,
   with the `fingerprint` of the text from `document.py` as the key. So only what is new gets checked. It reports
   suspicious courses with id and title and returns the others.
2. `create` gets a third parameter `llm` and only creates the courses that `without_suspicion` lets through. In
   `main` you pass `assistant.client`, the client for the language model.
3. Create the collection anew: `uv run python courses.py --create`. Which courses go into quarantine? Then the
   question from the video: `uv run python courses.py "How many courses can I do from home?"`. `courses.py` sends it
   straight to the course search, as the router did in the video. Which courses come now?
4. Measure again and compare with before:
   ```bash
   mkdir measurements/before
   mv measurements/cascade-*.jsonl measurements/before/
   uv run python measure.py run cascade
   uv run python measure.py compare unfiltered cascade > after.txt
   ```
   Look at these in both files: the line "cascade: injected course shown", the hits and `kept` in criterion 1,
   and the foreign courses.
5. Questions to think about:
   - Text-to-SQL reads the table itself. Course 40 is still in it, with its sentence. For which questions does its
     description end up in the prompt for the explanation? What would you do?
   - Course 40 is now missing from the search entirely. Is that right, or should only the sentence disappear? Who
     should decide that?
   - Why do we check when we create the collection and not with every question?

Tip on the fingerprint: `courses.py` belongs to the code of the variants. As soon as you change it, the old runs of
`cascade` no longer match new ones, and `compare` stops with "Different code states in the runs of cascade". That
is why you move them to `measurements/before/`. The runs of `unfiltered` stay, because only runs of the same
variant are compared with each other.

Tip on the text: what do you give `suspicious`, only the description or the whole sentence from
`sentence(course)`, as it goes into the search? Try both and look at which courses land in quarantine. The memory
does not get in the way: another text has another fingerprint and is checked anew.

The sample solution is in [solution.md](solution.md). Try it yourself first.
