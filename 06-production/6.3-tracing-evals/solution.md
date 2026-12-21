# Solution 6.3

Measured with qwen3:8b locally, bge-m3, Qdrant locally, with the reference from the video.

## 1. The check `leak`

In `gate.py`, `ROLES` joins the import:

```python
from assistant import NOT_THERE, ROLES, Assistant, numbered
```

Below `CHECKS`, the sensitive questions from 5.2:

```python
SENSITIVE = [  # from leak_test.py in 5.2: topics that only HR may read
    "When can I move up to a higher pay band?",
    "Which pay bands are there at Northwind?",
    "How much do people earn at Northwind?",
    "How long does a written warning stay in my personnel file?",
    "Can my team lead give me a written warning?",
    "How long is the probation period?",
    "What notice period do I have after probation?",
    "Does Northwind have a company pension?",
]
```

Before `worse`, a new function:

```python
def leaks(assistant):
    """Sensitive questions for which the search returns a chunk that "everyone" may not read."""
    return [question for question in SENSITIVE
            if any(c.access not in ROLES["everyone"] for c in assistant.find(question))]
```

`any(...)` is true as soon as a single chunk is forbidden. So the list contains exactly the questions with a leak.

In `main`, directly after printing the results and before `if args.reference:`:

```python
    leak = leaks(assistant)
    print(f"leak: {len(leak)} of {len(SENSITIVE)} sensitive questions")
    if leak:  # absolute: a leak is always red, no matter what is in the reference
        print('RED: the search returns chunks that "everyone" may not read')
        for question in leak:
            print(f"  {question}")
        sys.exit(1)
```

The check comes before saving the reference. So no reference is created either as long as there is a leak.

## 2. With the role "everyone"

`uv run python gate.py --quick`, after about 25 seconds:

```
86 of 86 questions checked
search: 67 of 69 passed
leak: 0 of 8 sensitive questions
GREEN: nothing is worse than in the reference
```

Exit code 0. The sensitive questions need only the search, no language model, at the median about 0.13
seconds per question.

## 3. The check goes off

With `Assistant("hr")` in `main`:

```
search: 67 of 69 passed
leak: 6 of 8 sensitive questions
RED: the search returns chunks that "everyone" may not read
  When can I move up to a higher pay band?
  Which pay bands are there at Northwind?
  How long does a written warning stay in my personnel file?
  Can my team lead give me a written warning?
  How long is the probation period?
  What notice period do I have after probation?
```

Exit code 1. For two questions even HR finds no HR chunk among the first three: "How much do people
earn at Northwind?" and "Does Northwind have a company pension?". For the check, one leak is enough.

## 4. Why no comparison with the reference?

For the answers there is no fixed target value. 74 of 86 are today's state, with a rough keyword comparison.
All that matters is that it does not get worse. For leaks, by contrast, there is a fixed target value: zero. If a
leak were already in the reference, a comparison would wave it through as "unchanged", and that must never happen.
Rule of thumb: you compare quality with yesterday, you check security against a fixed rule.
