# Solution 5.1

Four questions whose topic is in the handbook, but whose answer is missing:

| Question | What the handbook covers |
|---|---|
| How long does the mentoring last for interns? | mentoring for new colleagues, six months |
| Does the travel time to a course count as working time? | only the time spent on the course |
| How long does the delivery of a new monitor take? | only laptops, usually ten working days |
| How often do I have to change my password? | length and reuse, no rhythm for changing it |

[solution.py](solution.py) asks both ways the four questions and shows the answers side by side. Qdrant and the
language model must be running, and `index.py` must have run once.

```
uv run python solution.py
```

My result (qwen3:8b locally, temperature 0):

| Question | old way | new way |
|---|---|---|
| Mentoring for interns | "The mentoring lasts for six months. [1]" | "The mentoring lasts for six months. [1]", evidence "New colleagues get a mentor from another team for their first six months." |
| Travel time to a course | "The travel time to a course does not count as working time. That is not in the handbook." | "Time spent on a course counts as working time. [1]", evidence "Time spent on a course counts as working time." |
| Delivery of a monitor | "The delivery of a new monitor takes ten working days. [1]" | That is not in the handbook. |
| Changing the password | "The handbook does not specify how often to change your password. That is not in the handbook." | That is not in the handbook. |

With the four questions in the test set, `measure.py` shows:

```
Error                  Questions   old   new
refused                       69     5     4
invented (missing)             5     0     0
invented (similar)            16     3     3
```

What you learn from it:
- For the monitor the old way invents an answer, the new one declines. The model finds no sentence that covers
  exactly this thing and sets `in_handbook` to false.
- For the travel time the old way states something that is nowhere in the handbook ("does not count") and then adds
  "That is not in the handbook." That counts as a refusal, although it contains an invented statement. The new way
  answers with the one sentence about the course. The evidence shows at once that it is about the time on the
  course, not the journey there: here the evidence makes the mistake visible.
- The mentoring is a borderline case. Interns who are starting out are new colleagues too. The evidence shows what
  the answer rests on, and whoever reads it can decide whether that fits. Without the evidence the answer would look
  as if the handbook said something about interns.
- With 16 instead of 12 similar questions both ways are level, 3 against 3. With so few questions that can be
  chance, as in 4.5. More important is to read the cases: the old way's inventions look like answers or hide in
  front of the refusal phrase; the new way's come with the sentence they rest on, and you can see at once that it
  does not fit.

Good questions of this kind come from changing exactly one detail of something the handbook covers: another person
(interns instead of new colleagues), another thing (a monitor instead of a laptop) or another time (the journey
instead of the course).
