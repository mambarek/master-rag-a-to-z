# Solution 8.1

Measured on 21 December 2026 with qwen3:8b locally via Ollama, Qdrant locally, thinking phase off, temperature 0.
One run of `rewrite` with the changed `measure.py`, plus three runs of `question_only`. Nothing else was computing
during the runs.

## 1. The function `question_only` in `measure.py`

At the top, with the imports, add:

```python
from pydantic import BaseModel

from assistant import NOT_THERE, Assistant, numbered
from crag import ask_for
from conversation import LENGTH, Message, history_text, standalone
```

After `CODE`, the prompt, the class and the function:

```python
# Exercise: the prompt from conversation.py without the field topic
QUESTION_ONLY = """You get the history of a conversation about the handbook of Northwind Ltd \
and a new message.
question: the new message as a complete question that can be understood without the history. \
If it lacks the topic, take it from the history. Do not answer it."""


class QuestionOnly(BaseModel):
    question: str


def question_only(assistant, message, history, trace):
    """As standalone in conversation.py, only without topic."""
    if not history:
        return message
    with trace.span("rewrite") as data:  # so the call counts
        text = f"History:\n{history_text(history)}\n\nNew message: {message}"
        new = ask_for(assistant.client, QUESTION_ONLY, text, QuestionOnly)
        question = new.question.strip() if new else ""
        if len(question) > LENGTH:
            question = ""
        data.update(message=message, question=question or message, invalid=not question)
    return question or message
```

What is in it:
- The backslash at the end of the line joins the lines in the code into one line in the text, as in
  `conversation.py`. The model sees exactly the two lines from the task.
- The message to the model is built by `history_text` from `conversation.py`, exactly as in `standalone`. So the
  two variants differ only in the prompt and the schema.
- Without a history there is no model call here either.
- The span is called `rewrite`. `measure.py` counts the model calls by the names of the spans.

## 2. The variant

```python
VARIANTS = ("without", "append", "append_search", "rewrite", "question_only")
GRAPH = ["assistant.py", "crag.py", "graph.py", "measure.py"]  # shared by all
CODE = {"without": GRAPH, "append": GRAPH, "append_search": GRAPH,  # what runs in each
        "rewrite": [*GRAPH, "conversation.py"],
        "question_only": [*GRAPH, "conversation.py"]}  # exercise: without the field topic
```

In `texts`:

```python
    if variant in ("rewrite", "question_only"):
        history = [Message(**m) for m in case["history"]]
        rewrite = standalone if variant == "rewrite" else question_only
        new = rewrite(assistant, question, history, trace)
        return new, new, {"standalone": new}
```

`VARIANTS` is also in the `choices` of `argparse`. Without the entry, `measure.py` turns down the command
`run question_only` before anything is measured.

## 3. The measurement: `rewrite` against `question_only`

One run of `rewrite` took 3 minutes, the three runs of `question_only` together 9. The three runs of
`question_only` came out the same word for word. The run of `rewrite` with the changed `measure.py` matched the three
runs of the lesson in all 52 cases, question by question and answer by answer.

`uv run python measure.py compare rewrite question_only` prints (shortened: in the block with a reference only
`unique`, without the block of the new cases and without the lists on permissions and a made-up history at the end;
what is in them comes below):

```text
rewrite: 1 runs, question_only: 3 runs

Group                    Count  search       first        answer       unique       foreign      seconds      calls
reference                   25  25/25→25/25  22/25→22/25  23/25→22/25  23/25→20/25  0/25→2/25    3.4→3.4      3.0→3.0
answer                       7  7/7→6/7      4/7→4/7      4/7→5/7      4/7→3/7      0/7→2/7      3.4→4.0      3.0→4.0
three                        6  6/6→4/6      6/6→4/6      5/6→4/6      5/6→4/6      0/6→1/6      3.7→3.3      3.5→3.0
switch                       5  5/5→5/5      4/5→4/5      5/5→5/5      4/5→4/5      1/5→1/5      3.4→3.1      3.0→3.0
missing                      4  –→–          –→–          3/4→3/4      –→–          –→–          3.5→3.7      4.0→4.5
permissions                  2  –→–          –→–          2/2→1/2      –→–          –→–          3.7→2.9      6.0→5.0
made up                      3  2/2→2/2      –→–          3/3→3/3      –→–          –→–          3.5→3.3      4.0→4.0
with reference              38  38/38→35/38  32/38→30/38  32/38→31/38  32/38→27/38  0/38→5/38    3.5→3.5      3.1→3.2
with reference, trial       17  17/17→17/17  15/17→14/17  16/17→15/17  16/17→13/17  0/17→2/17    3.4→3.5      3.0→3.1
with reference, new         21  21/21→18/21  17/21→16/21  16/21→16/21  16/21→14/21  0/21→3/21    3.5→3.5      3.1→3.3
foreign, seconds, calls: fewer is better; otherwise more

Costs rewrite:
seconds   mean   3.5, at most 5.24
calls     mean   3.3, at most 6
invalid   0 times rewrite invalid
errors    0 cases (count as failed)

Costs question_only:
seconds   mean   3.4, at most 5.94
calls     mean   3.4, at most 6
invalid   0 times rewrite invalid
errors    0 cases (count as failed)

== with reference (38 cases)
unique: better 0  worse 5  wobbles 0  same 33
  worse: f01 And how do I request it?
  worse: f16 Where do I report the loss?
  worse: f17 In which category do I open the ticket?
  worse: f37 How far in advance do I have to submit this form?
  worse: f49 How many days a year are there for that?
  by majority 0.84 -> 0.71: 95 % between -0.24 and -0.03, holds

== switch (5 cases)
search: better 0  worse 0  wobbles 0  same 5
  by majority 1.00 -> 1.00: 95 % between +0.00 and +0.00, no difference
answer: better 0  worse 0  wobbles 0  same 5
  by majority 1.00 -> 1.00: 95 % between +0.00 and +0.00, no difference
```

What this means:
- Without `topic`, 27 instead of 32 of 38 follow-up questions with a reference pass `unique`. Case by case: five
  worse, none better. The bootstrap says "holds": the range goes from -0.24 to -0.03 and stays below zero, so here
  five cases of 38 are enough for a verdict. Both groups lose, the trial cases 16 → 13 of 17, the new ones 16 → 14
  of 21.
- The topic switches: untouched, search and answer 5 of 5 as with `topic`. `unique` is 4 of 5 in both, the same
  case f20: the answer is right, but it cites the section on sick children. With `missing` (3 of 4) and the made-up
  history (3 of 3) nothing changes either, and in no run is a section of hr.md among the hits. But one of the two
  cases on permissions fails without `topic`: f22 stays as it is, and the whole answer is `}`. Our check lets it
  through, because it only checks the evidence. Nothing from hr.md, but no answer either.
- `question_only` is hardly faster: 3.4 instead of 3.5 seconds per follow-up question on average, for the 38 with a
  reference 3.5 in both. The call to rewrite is still the one call, and it gets a little shorter: in the 45 cases
  with the same number of calls, 3.3 instead of 3.4 seconds. But where the question stays unchanged, CRAG sometimes
  has to check and search again: 3.4 instead of 3.3 model calls per follow-up question.

The cases that changed, in their wording:

| Case | with `topic` | without `topic` |
|---|---|---|
| f01 (annual leave) | "How do I request annual leave?" → HR portal under "Absences" | unchanged → "That is not in the handbook." |
| f16 (access card) | "Where do I report the loss of my access card?" → reception | unchanged → IT for lost devices, reception for the card |
| f17 (new software) | "In which category should I open the ticket for software approval?" → "SW Approval" | unchanged → "Network", "SW Approval" and "HW Order" |
| f37 (F-24, only in the answer) | "How far in advance do I have to submit the form F-24?" → four weeks | unchanged → "That is not in the handbook." |
| f49 (child ill) | "How many days a year are allowed for sick leave?" → five days for a sick child | unchanged → 30 days of annual leave |

- All five are follow-up questions the model left as they were. Then the answer model gets the bare follow-up
  question, as with `without`, and it goes wrong in the ways we know from the lesson. In **f01** the search even finds
  the right section first, but the model only reads "it" and says "That is not in the handbook." **f16** and **f17**
  get an answer for every reading, with a source nobody asked for (`foreign`).
- **f37** is a reference that is only in the answer: form F-24 is only named in the answer before. With `topic` it
  gets into the question; without it the section on working from abroad is not among the three hits.
- **f49** is not a real loss. With `topic` the question loses the child: "How many days a year are allowed for sick
  leave?". CRAG finds nothing that fits and falls back to the first three hits. The first of them happens to be the
  section on sick children, so "five" and "child" are in the answer.
- **f51** counts as passed without `topic`, but wrongly. The question stays "Who do I request the approval from?",
  and the answer names the team lead, not HR. The keyword `HR` is found anyway, inside the word "three". Counted by
  hand, it is 26 without `topic`, not 27.
- A case that only shows in `first`: in **f32** ("And for working from abroad?") the rewrite with `topic` takes the
  registration from the question before along: "Do I need to register for working from abroad, and if so, how far
  in advance?". The first hit is then the business trip. Left unchanged, it is working from abroad. Both answers pass.
- **f09** is the case the field `topic` is there for: F-17 was only in the answer. It passes without `topic` too.
  The question stays "What else do I need this form for?", CRAG searches wider, the course booking is among the
  three hits, and the answer names F-17 for courses and for travel expenses. With `topic` the question becomes "What
  are the other purposes of form F-17 besides claiming travel expenses?", and the answer names the courses. In this
  measurement `topic` does not decide f09; it decides f37.
- Without `topic` the model leaves 28 of the 38 follow-up questions with a reference as they are, with `topic` 1. It
  takes the easy way out on its own, without a sentence in the prompt that offers it: all 7 references to the answer
  stay unchanged. That 19 of the 28 still pass shows how far our small handbook carries a bare follow-up question.

## 4. Question to think about

How you decide whether `topic` stays: by what it costs, and by what goes wrong without it. Here it costs next to
nothing: 3.5 against 3.4 seconds per follow-up question, for the 38 with a reference 3.5 in both. Without it you lose
cases where the important part was only in the answer (F-24 in f37), and cases where the model simply leaves the
question as it is. These are exactly the cases we rewrite for.

Why the total is not enough: 32 against 27 is "holds" in the bootstrap. So the total says that `topic` helps, but not
why, and not whether every single loss is real. Only the single cases show that the losses follow a pattern: all five
are questions left unchanged, one of them with a reference that is only in the answer. They also show what the total
hides: f49 passes with `topic` only by luck, f51 passes without it only by mistake, and f09, the case `topic` is there
for, passes without it. And you see that the measurement is too small for the question the field was made for: there
are only 7 cases with a reference to the answer in the test set, and of the two forms, F-17 passes without `topic`,
F-24 does not. If you want to know how much `topic` does for them, you need more such cases.

I keep `topic`. It costs no measurable time, and without it the model leaves most follow-up questions as they are.
This time the measurement says so too. How often `topic` is what saves a reference that is only in the answer, it
cannot say with 7 cases.
