# Exercise 6.6

In the video the rules did not find a single name. Names have no fixed format like an IBAN or an email address. But
some of them follow an anchor word: "Mr Fisher", "Ms Winter", "Mrs Holloway". How much does a rule for these cases
bring if the language model is searching as well anyway?

Preparation:
1. Your `.env` from 6.1 (template in `.env.example`), Ollama with qwen3:8b as in the video.
2. All commands run in the folder of this lesson.

Tasks:
1. Measure the state before your change on the development set:
   `uv run python measure_detection.py rules --data personal_data_dev.jsonl`
   and `uv run python measure_detection.py both --data personal_data_dev.jsonl` (about a minute).
2. In `PATTERNS` in `personal_data.py`, add a rule `"NAME"` for a capitalized word after "Mr", "Mrs" or "Ms". As in
   the rule for the employee number, the anchor word does not belong to the finding.
3. Improve the rule using only the development set, as often as you like: which names does it find, which false
   alarms does it bring?
4. When you are happy with it, measure **once** on the test set: `uv run python measure_detection.py both`. How many
   names does `detect()` find now, and which new false alarms come along?
5. Question to think about: in the video you saw which names in the test set are missed. What does that mean for
   your measurement in task 4?

Afterwards you undo the change to `personal_data.py`.

Tip for 2: a lookbehind like `(?<=Employee number )` must have a fixed length. For three anchor words you join three
lookbehinds with `|` in a group, for example `(?:(?<=Mr )|(?<=Ms ))`.

The solution is in [solution.md](solution.md). Try it yourself first.
