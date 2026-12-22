# Solution 7.5

Measured on 22 December 2026 with qwen3:8b locally via Ollama, Qdrant locally, thinking phase off, temperature 0. One
run each of `two` and `reversed`, as in the task. I compared them with the three runs of `multi_step` and `router`
from the lesson; their three runs each came out the same question by question: the same answers, sources, ways and
follow-up questions. Nothing else was computing during the runs.

## 1. The variant `two` in `measure.py`

At the top, with the variants:

```python
VARIANTS = ("once", "multi_step", "router", "without_index", "two", "reversed")
GRAPH = ["assistant.py", "crag.py", "graph.py", "multi_step.py", "measure.py"]
CODE = {"once": GRAPH, "multi_step": GRAPH, "router": GRAPH,  # what runs per variant
        "two": GRAPH, "reversed": GRAPH,  # exercise: limit 2, order reversed
        "without_index": ["assistant.py", "document.py", "index.py", "without_index.py",
                          "measure.py"]}
```

`reversed` from the extra is in there straight away. In `answer_for`:

```python
    import multi_step
    from assistant import Assistant
    from multi_step import answer, build_graph

    if variant == "two":
        multi_step.MAX_STEPS = 2  # exercise: at most two steps
    graph = build_graph(Assistant(), router=variant in ("router", "reversed"))
    way = {"once": "simple", "multi_step": "multi_step", "two": "multi_step",
           "router": "", "reversed": ""}[variant]
```

What is in it:
- `after_step` only reads `MAX_STEPS` when the graph runs, and it reads it from the module `multi_step`. That is why
  it is `import multi_step` and `multi_step.MAX_STEPS = 2`. A `from multi_step import MAX_STEPS` only creates a name
  of your own; if you set that to 2, the module notices nothing.
- With `two`, `way` sets the way `multi_step`, without the router, just like with `multi_step`. So the two variants
  differ only in the limit.
- `multi_step.py` stays unchanged. That keeps the runs `multi_step` from the lesson comparable.
- `measure.py` is part of the fingerprint. That is no problem here: `compare` only checks the code within one
  variant, and of `two` there are only runs with the new state.
- `VARIANTS` is also in the `choices` of `argparse`. Without the entry, `measure.py` rejects the command `run two`
  before anything is measured.

## 2. The measurement: `multi_step` against `two`

`uv run python measure.py compare multi_step two` prints (shortened: the blocks "earlier (from 7.4)" and
"chain (new)" are left out, they show nothing new):

```text
multi_step: 3 runs, two: 1 runs

Group                    Count  Search         Both           Answer         Seconds        Calls
direct                      24  24/24 → 24/24  – → –          24/24 → 24/24  7.5 → 5.6      7.2 → 5.1
rephrased                   17  17/17 → 17/17  – → –          17/17 → 17/17  7.8 → 5.8      7.3 → 5.2
identifier                   5  5/5 → 5/5      – → –          3/5 → 3/5      8.9 → 6.5      8.0 → 5.6
multiple                    10  10/10 → 10/10  10/10 → 10/10  8/10 → 8/10    10.1 → 7.3     7.5 → 4.9
missing                      5  – → –          – → –          5/5 → 5/5      9.7 → 7.9      13.0 → 11.0
everyday                    18  17/18 → 17/18  – → –          14/18 → 14/18  8.2 → 6.1      7.8 → 5.8
similar                     12  – → –          – → –          9/12 → 9/12    7.5 → 6.3      9.1 → 7.8
other words                 15  14/15 → 14/15  – → –          13/15 → 13/15  7.6 → 6.0      7.1 → 5.5
chain                       15  15/15 → 15/15  12/15 → 12/15  10/15 → 10/15  7.5 → 6.1      7.3 → 5.7
off topic                   16  – → –          – → –          14/16 → 14/16  8.5 → 7.6      10.6 → 9.6
chain (trial)               10  10/10 → 10/10  7/10 → 7/10    8/10 → 8/10    7.7 → 6.1      6.6 → 5.1
chain (new)                  5  5/5 → 5/5      5/5 → 5/5      2/5 → 2/5      7.1 → 5.9      8.8 → 6.8
multiple (new)               2  2/2 → 2/2      2/2 → 2/2      2/2 → 2/2      7.0 → 5.6      5.5 → 4.0
multiple (trial)             3  3/3 → 3/3      3/3 → 3/3      3/3 → 3/3      11.3 → 7.6     8.0 → 5.0
off topic (trial)           10  – → –          – → –          9/10 → 9/10    8.8 → 8.1      11.1 → 10.0
off topic (new)              6  – → –          – → –          5/6 → 5/6      7.8 → 6.7      9.8 → 8.8
known misses                 4  2/4 → 2/4      – → –          2/4 → 2/4      7.6 → 5.5      7.2 → 6.0

Costs multi_step:
seconds          mean    8.1, at most 13.11
calls            mean    8.1, at most 17
steps            mean    2.3, at most 3
partial_answers  mean    1.5, at most 3
length           mean  148.8, at most 448
echo             0 follow-up questions were the prompt
invalid          0 model answers without valid JSON
errors           0 questions with an error (count as failed)

Costs two:
seconds          mean    6.3, at most 10.41
calls            mean    6.3, at most 11
steps            mean    1.9, at most 2
partial_answers  mean    1.2, at most 2
length           mean  117.0, at most 332
echo             0 follow-up questions were the prompt
invalid          0 model answers without valid JSON
errors           0 questions with an error (count as failed)

== all (137 questions)
search: better 0  worse 0  wobbles 0  same 104
  by majority 0.98 -> 0.98: 95 % between +0.00 and +0.00, no difference

both: better 0  worse 0  wobbles 0  same 25
  by majority 0.88 -> 0.88: 95 % between +0.00 and +0.00, no difference

answer: better 0  worse 0  wobbles 0  same 137
  by majority 0.85 -> 0.85: 95 % between +0.00 and +0.00, no difference

== chain (15 questions)
search: better 0  worse 0  wobbles 0  same 15
  by majority 1.00 -> 1.00: 95 % between +0.00 and +0.00, no difference

both: better 0  worse 0  wobbles 0  same 15
  by majority 0.80 -> 0.80: 95 % between +0.00 and +0.00, no difference

answer: better 0  worse 0  wobbles 0  same 15
  by majority 0.67 -> 0.67: 95 % between +0.00 and +0.00, no difference
```

**The chains:** 10 of 15, as with three steps. Among the trial chains 8 of 10, among the new ones 2 of 5, both as
before. With `once` it was 8. So two steps already win both chains that the loop wins over `once`, the emergency
number and the trip to a conference; the third step wins none. `both` stays at 12 of 15: the places are with the
model with two steps as well, as they already were with `once`.

**What is lost:** nothing. All 137 questions pass or fail with two steps exactly as with three. The third step does
run: in 54 of the 137 questions the loop takes it, and in 41 of them it adds a partial answer. In 32 of these 41 a
sentence repeats what is already there, with at least half of its words the same (counted as in section 4). Not one
check changes. Four examples from the first run `multi_step`:

| Question | second follow-up question | what the third step added |
|---|---|---|
| What do I have to collect on my first day, and what do I have to set up? | "What is the location where you get your access card?" | "You get your access card at reception on your first day. [3]", the same as the sentence before it |
| Who pays for my office chair at home? | "What is the one-off allowance amount for the chair and desk?" | "The one-off allowance for the chair and desk is £300 [1].", the £300 was already in the answer |
| How long do deliveries from Paperworld North take in December? | "What is the reference [1] in the handbook?" | "Reference [1] in the handbook is titled 'Purchasing and Suppliers › Notices from Suppliers'." |
| How do I request leave? | "What are the steps to follow after submitting a leave request?" | "Your team lead decides within five working days. [1]" |

Twice the third step repeats what is there, once it asks about a source number of its own answer, and once it adds a
correct sentence that nobody asked for.

**What stays the same:** No question gets better either. With `similar` it stays at 9 of 12, one fewer than with
`once`: "How many days of special leave do I get for my brother's wedding?" already gets an answer with content in
the second step, after the follow-up question "What is the policy on special leave for family events in the
handbook?". So the damage from following up comes with two steps already.

**The costs:** A question takes 6.3 instead of 8.1 seconds on average, at most 10.4 instead of 13.1. It needs 6.3
instead of 8.1 model calls. The answers are 117.0 instead of 148.8 characters long on average. The echo, as
`measure.py` counts it, does not come at all: 0 times in the one run, and 0 times per run with three steps as well.
It only comes in other words: for "Thanks, that helps." the follow-up question is "What specific information about
the handbook of Northwind Ltd is still needed to fully answer the question?". `measure.py` only counts follow-up
questions that begin with the sentence from the prompt.

**The bootstrap:** "no difference" for all questions and for the chains, 95 % between +0.00 and +0.00. Not a single
question changed, so there is nothing that could be chance either. One run of `two` is enough here: in 96 of the 137
questions its answer is word for word that of `multi_step`, in the other 41 it is the same answer without the third
partial answer.

**Is the third step worth it?** Not with our handbook and our model. On the way `multi_step` it costs 1.8 seconds and
1.8 model calls per question and saves no question at all. It is not the third hop of a long chain: each of our
chains needs exactly two places. It is a second chance for when the first follow-up question misses, and in our runs
that never paid off. What it adds are mostly repetitions. By this measurement the limit 2 would be enough; the code of
the course stays at 3, as in the video. In practice that costs little. With the router, 8 of the 137 questions run
through the loop at all.

## 3. Extra: the order of the ways

In `multi_step.py`, class `Classification`:

```python
    way: Literal["none", "multi_step", "simple"]
```

The prompt `CLASSIFY` stays as it is. So that `compare` also shows the table "kind × way" and the handbook questions
at `none` for `reversed`, one line in `compare` needs to change:

```python
    if b in ("router", "reversed"):
```

`uv run python measure.py compare router reversed` prints (shortened to the table of the ways and the block for all
questions). The heading still says "Router", but the table counts the ways of the second variant, here `reversed`:

```text
Router, kind × way:
Kind                    none      simple  multi_step
direct                     0          23           1
rephrased                  1          16           0
identifier                 0           5           0
multiple                   0           4           6
missing                    1           4           0
everyday                   6          12           0
similar                    1          11           0
other words                1          14           0
chain                      1          13           1
off topic                 14           2           0

Questions about the handbook at “none”: 11 by majority, 11 in any run
  majority: Is there a canteen in Bristol?
  majority: My daughter has a fever and can't go to nursery. What do I have to do?
  majority: F-31?
  majority: Who pays for my office chair at home?
  majority: Can my partner come and see me at the office?
  majority: Left my phone on the train
  majority: I'm moving, can I get time off?
  majority: Can I get a Python book paid for?
  majority: How many days of special leave are there for a divorce?
  majority: By when do I have to let people know if I'm in bed with flu?
  majority: Can I fly to a conference in Edinburgh if the train takes five hours?

== all (137 questions)
search: better 0  worse 0  wobbles 0  same 104
  by majority 0.89 -> 0.89: 95 % between +0.00 and +0.00, no difference

both: better 0  worse 0  wobbles 0  same 25
  by majority 0.84 -> 0.84: 95 % between +0.00 and +0.00, no difference

answer: better 0  worse 0  wobbles 0  same 137
  by majority 0.81 -> 0.81: 95 % between +0.00 and +0.00, no difference
```

The order alone changes nothing for us. Eleven handbook questions end up at `none`, the same eleven as with `router`,
among them the daughter with a fever. And not only that: all 137 questions take the same way as in the first run
`router`, with the same follow-up questions and word for word the same answer. The time stays the same too, 2.8
seconds per question with both variants.

Whether the run really computed with the reversed order is shown by the fingerprint: it only fits the version of
`multi_step.py` with `Literal["none", "multi_step", "simple"]`.

Why does nothing change? The schema only fixes which values are valid. Which way the model chooses is steered above
all by the prompt `CLASSIFY`, which describes the three ways. So if you want fewer handbook questions at `none`, the
order is not the lever. With another model or without temperature 0 that can look different. Then you measure it the
same way.

Afterwards, put the order back: `Literal["simple", "multi_step", "none"]`.

## 4. Where do the repetitions come from?

Two places in `multi_step.py`:
- In `step`, every step calls `decide` with the follow-up question and **all chunks so far**. So the chunks from
  step 1 are with the model again, and it can answer the follow-up question with the same facts, in other words.
- `answer` joins the partial answers with `" ".join`. Before that, `step` only filters out partial answers that are
  the same word for word (`text not in answers`).

Roughly counted in the three runs `multi_step`: 63 of 137 questions have two or three partial answers. In 52 of them a
sentence is there almost twice, that is with at least half of its words the same. In every run it is the same
questions. Example: "If you work more than six hours, a break of at least 30 minutes is required." and at the end "A
break of at least 30 minutes is required if you work more than six hours." The third step brings both that repetition
and, just before it, "The maximum duration allowed for the break is not specified in the handbook.", which nobody
asked about.

Where it could be prevented, and what that costs:
1. **Summarise at the end.** One more call that merges the partial answers into one answer without repetitions and
   keeps the source numbers. On the way `multi_step` that costs one model call per question; with our 8.1 calls in
   8.1 seconds, roughly one more second. The model may lose source numbers or leave something out. Only a measurement
   shows whether it pays off.
2. **Not:** calling `decide` once more at the end, with the original question and all chunks. That is exactly what
   `once` does. With `once`, all places were already with the model for 12 of 15 chains, and still only
   8 of 15 passed. The gain of the loop came from asking explicitly: with the loop, `both` stays at 12, and still two
   more chains pass. Such a final call would probably give that away again.
3. **Show only the new chunks in the step.** Then the model would repeat less. But the numbers `[1]`, `[2]` no longer
   fit `chunks`, and in a chain the second step lacks the context from the first.
4. **Remove equal sentences in the code, without a model.** That costs nothing, but it only finds sentences that are
   the same word for word. "Form F-22 is needed for orders above £500." and "Form F-22 is required for orders above
   £500." from the answer to "What is form F-22 for?" both stay.
