# Solution 6.5

Measured on 21 December 2026 with qwen3:4b-instruct-2507-q4_K_M and qwen3:8b locally through Ollama, bge-m3,
bge-reranker-v2-m3, Qdrant locally, with the reference from the video. Your numbers may differ a little, above all
the times.

## 1. The sentence in the rules

In `assistant.py`, the third line of `RULES` changes:

```python
RULES = """You answer questions about the handbook of Northwind Ltd.
evidence: Copy the sentences from the sources that answer the question, word for word.
Each sentence on its own, as a separate entry, without a source number like [1]. If there is none, the list stays empty.
in_handbook: true only if the evidence covers exactly the thing asked about,
not just a similar one.
answer: at most two short sentences from the sources, with the source number like [1].
If false, it stays empty."""
```

The line gets longer than usual. Do not wrap it: a line break instead of a space is a different prompt for the
model, and your numbers would no longer be comparable.

By the way: with the rules, the state from `cache.py` changes as well. So no entry in the answer cache is valid any
more, just as after a change to the handbook.

## 2. Does the 4b model pass the gate now?

```
                                 passed   wrong  ms per   median   vs. the reference
                                           form   token            better      worse
qwen3:4b-instruct-2507-q4_K_M     67/86       4    14.4    1.1 s        4         11
  worse: 13, 19, 21, 28, 43, 46, 56, 59, 60, 65, 74
qwen3:8b                          71/86       2    23.1    2.0 s        3          6
  worse: 6, 38, 53, 70, 80, 86
```

In the video the 4b model was at 64 of 86, with 9 answers "wrong form" and 14 worse than the reference.

- The sentence works: "wrong form" falls from 9 to 4, passed rises from 64 to 67. Against itself before, 8 answers
  are better and 5 worse. In the video, 22 of its answers had a source number in the evidence; now none has. The
  four answers with the wrong form that are left are copying mistakes the sentence does not cover: "F-2 4" with a
  space (13, 60), "09: 00" (56), and 'Avon' in single quotes where the handbook has double quotes (19).
- The gate still does not hold: 11 questions that qwen3:8b answers correctly, the 4b model answers wrongly. Six of
  them it refuses, although the answer is in the handbook (21, 28, 46, 59, 65, 74), four have the wrong form, and
  once a keyword is missing (43). The gate is red, and 11 losses are not something you can read away.

## 3. What the same sentence does to qwen3:8b

qwen3:8b passes 71 instead of 74 questions. Three fewer sounds small, but behind it are 3 answers that got better
and 6 that got worse. The gate is red for qwen3:8b as well. The 6 losses:

- **Twice the quotation marks (6, 38).** Both times the trouble starts at the straight double quotes in the
  handbook, as in "Report phishing" and "SW Approval". In the JSON answer the model would have to write them as
  `\"`. An example with `uv run python models.py --raw qwen3:8b 38`:

  ```
  Question 38: I clicked a link in a suspicious email. What now?
  evidence:    ["Do not forward suspicious emails; report them with the 'Report …
  in_handbook: True
  answer:      If you have already clicked a link, call the IT emergency number …
  supported: no → shown: That is not in the handbook.
  ```

  The evidence is the whole paragraph as one entry, with 'Report phishing' in single quotes. Other quotation
  marks, and the word-for-word check from 5.1 rejects it. In question 6 the evidence ends right before
  "SW Approval", and the model sets `in_handbook` to false. Before, both answers were right.
- **Once a part is missing (70).** "Yes, you can get time off for moving house. [1]": the one day of special leave
  is missing. Before, the answer had it.
- **Three times an answer instead of "That is not in the handbook." (53, 80, 86).** The answer to these questions
  is not in the handbook, and before, qwen3:8b said so. Now it answers 80 with "Standard class rail travel is
  reimbursed in full. [1]", although the handbook says nothing about a Railcard, and 53 with a guess from the
  authenticator app on the work phone. Only 86 is arguably not wrong: "The evidence does not specify the number of
  guests that may be brought into the office at the same time." That is a refusal in other words. But
  `in_handbook` is true, so the assistant shows this sentence instead of its own.

## 4. Would you keep the sentence?

For the 4b model it is not enough. For qwen3:8b it does harm: it costs 6 answers that were right before, and only 3
get better. So we would not ship it.

If you want it anyway, read the losses first, as here in part 3. Question 86 also shows a limit of the gate: for a
question without an answer it only accepts the fixed sentence, so a refusal in other words counts as a loss.
Whether that is fair, only reading tells you. Only when every loss is explained do you create a new reference with
`uv run python gate.py --reference`. From then on the gate compares every further change with the new state.

How sensitive the answers are shows a comparison from the video: with the same prompt, models.py gave qwen3:8b
the same answer as the reference from `gate.py` for all 86 questions. Here one sentence is enough, and 49 of the 86
answers change, 9 of them between passed and failed.

Afterwards you undo the change to `RULES`.
