# Solution 7.4

Measured on 21 December 2026 with qwen3:8b locally through Ollama, Qdrant locally, thinking phase off, temperature 0.
Nothing else was computing during the runs. The two runs `narrow` came out the same question by question: the same
answers, ways and sources. The same goes for the three runs `hand` I compared them with, with the same files
`assistant.py` and `crag.py`.

## 1. The graph without `wider`

Copy `graph.py` to `graph_narrow.py`. In `after_grade` it then goes to `rephrase` instead of `wider`:

```python
def after_grade(s):
    """If one fits, we are done. Otherwise rephrase straight away, without wider.
    After the second search fall back."""
    if s["chunks"]:
        return END
    return "rephrase" if s["searches"] < MAX_SEARCHES else "fallback"
```

The route function `after_wider` goes completely, and in `build_graph` so does the function `wider`. At the end of
`build_graph` four nodes and two conditional edges remain:

```python
    g = StateGraph(State)
    g.add_node("search", search)
    g.add_node("grade", grade_first)
    g.add_node("rephrase", rephrase_question)
    g.add_node("fallback", fallback)
    g.add_edge(START, "search")
    g.add_edge("search", "grade")
    g.add_conditional_edges("grade", after_grade, ["rephrase", "fallback", END])
    g.add_conditional_edges("rephrase", after_rephrase, ["search", "fallback"])
    g.add_edge("fallback", END)
    return g.compile()
```

The docstrings fit in with that: at the top "Exercise 7.4: the graph from graph.py without the node wider.", for
`build_graph` "Four nodes, two route functions." `uv run python graph_narrow.py --mermaid` then shows these edges:

```text
__start__ --> search;
grade -.-> __end__;
grade -.-> fallback;
grade -.-> rephrase;
rephrase -.-> fallback;
rephrase -.-> search;
search --> grade;
fallback --> __end__;
```

What is in it:
- The list of targets in `add_conditional_edges` must fit the route function. If `"wider"` is still in it, `compile`
  stops: "At 'grade' node, 'after_grade' branch found unknown target 'wider'". If, on the other hand, `"rephrase"` is
  missing, `compile` builds the graph without complaint, and only the first run that wants to go there ends with a
  `KeyError`. I tried both.
- `grade` stays as it is. After the new search, too, it grades against the original question, `s["question"]`, and
  sets the way `new`.
- The counter and the limit stay as well. The circle from `rephrase` via `search` and `grade` back to `rephrase` ends in
  the fallback after the second search.
- Why a copy and not a switch in `graph.py`? That way `graph.py` stays unchanged for this task, and so does its
  fingerprint. Your runs `graph` stay comparable until you change `graph.py` itself in the extra.

## 2. The variant `narrow` in `measure.py`

One more line in `CODE`:

```python
CODE = {"without": ["assistant.py"], "hand": ["assistant.py", "crag.py"],  # search and check
        "graph": ["assistant.py", "crag.py", "graph.py"],
        "narrow": ["assistant.py", "crag.py", "graph_narrow.py"]}  # exercise: without wider
```

In `find_for` a condition chooses which file the graph comes from:

```python
    if variant == "narrow":
        from graph_narrow import build_graph, find_in_graph
    else:
        from graph import build_graph, find_in_graph

    graph = build_graph(assistant)
    return lambda question, trace: find_in_graph(graph, question, trace)
```

And in `main` for `run`:

```python
    p.add_argument("variant", choices=["without", "hand", "graph", "narrow"])
```

What is in it:
- The fingerprint goes over the files this variant lives in: `assistant.py` searches and answers, `crag.py` supplies
  `grade` and `rephrase`, `graph_narrow.py` the flow. If you change one of them, old and new runs do not mix.
- Both files offer the same names, `build_graph` and `find_in_graph`. That is why the rest of `find_for` stays the
  same. The import is inside the function, as with `hand`: it only runs when the variant is needed.
- Without the entry in `choices`, `argparse` rejects the command `run narrow` before anything is measured.

## 3. The measurement: `hand` against `narrow`

`uv run python measure.py compare hand narrow` prints (the second line only comes with the extra from section 4):

```text
hand: 3 runs, narrow: 2 runs
Model calls for checking per run: hand 133, 133, 133; narrow 137, 137

Group                  Count  Search w/o → with   Answer w/o → with   Seconds w/o → with
direct                    24  24/24 → 24/24       24/24 → 24/24       2.6 → 2.5
rephrased                 17  17/17 → 17/17       16/17 → 16/17       2.5 → 2.5
identifier                 5  5/5 → 5/5           3/5 → 3/5           2.7 → 2.7
multiple                   5  5/5 → 5/5           3/5 → 3/5           3.5 → 3.4
missing                    5  – → –               5/5 → 5/5           3.5 → 3.0
everyday                  18  17/18 → 17/18       13/18 → 13/18       2.8 → 2.9
similar                   12  – → –               10/12 → 11/12       2.4 → 2.5
other words               15  14/15 → 13/15       13/15 → 12/15       2.5 → 2.6
known misses               4  2/4 → 1/4           2/4 → 1/4           2.9 → 3.6
new questions             13  13/13 → 13/13       12/13 → 12/13       2.5 → 2.5

Ways with narrow:
first      166 times, search passed after it 156 of 156
new          4 times, search passed after it 4 of 4
fallback    32 times, search passed after it 2 of 8
Model calls for checking per question: mean 1.4, at most 3
Seconds per question: mean 2.7, at most 4.6

search: better 0  worse 1  wobbles 0  same 83
  worse: Is there a commuter benefit?
  by majority 0.98 -> 0.96: 95 % between -0.04 and +0.00, may be chance

answer: better 1  worse 1  wobbles 0  same 99
  worse: Is there a commuter benefit?
  by majority 0.86 -> 0.86: 95 % between -0.03 and +0.03, may be chance
```

The ways count over both runs, so per run it is 83 times `first`, 2 times `new` and 16 times `fallback`. With `hand`
it was 83 times `first`, 11 times `wider` and 7 times `fallback`.

Which question took which way, `compare` does not show, and neither which question got better. That is in the runs
themselves: in `measurements/narrow-1.jsonl` every question has a line with `way`, `text`, `found` and `messages`.
Search there for `"way": "new"`, for example, and put the line next to the same question in
`measurements/hand-1.jsonl`.

**The known misses:** the search now finds only one of four instead of two. With `hand` both came through `wider`.
Now only the question about WhatsApp finds the right place, through the way `new`, more on that in a moment. Lost is
the commuter benefit: it is rephrased, the new search does not find the right place, and the fallback comes:

| Question | with `hand` | with `narrow`: new question | with `narrow`: answer |
|---|---|---|---|
| Is there a commuter benefit? | `wider`, place 9: "Yes, there is a commuter benefit in Bristol where employees get £50 a month towards a bus or rail season ticket. [1]" | "Does the company offer a commuter benefit program?" | "That is not in the handbook." |

The other two known misses fail with both variants. With `hand`, `wider` does find a section for each, just not the
one that answers the question: for "What's the latest I can get to the office?" the opening hours of the building
instead of the core hours, for "Can I take flexi days?" `Flexitime` instead of `Overtime`.

**The way `new`:** it now runs twice per run, with `hand` not once.
- "Can I put WhatsApp on my work laptop?" becomes "Is it permissible to install WhatsApp on a work issued laptop?".
  Among the new first three the strict check finds a fitting one. The answer: "You can install approved programs
  yourself from the software catalogue. If WhatsApp is not in the catalogue, you need to request it through a ticket
  in the "SW Approval" category." Right, with the keyword SW Approval. With `hand` it was right as well, through
  `wider` at place 5. So this miss is rescued by the rephrasing too, without `wider`.
- "Do I have to clock in?" becomes "Is it required to record arrival time?" and finds `Time Recording`. The answer is
  word for word the same as with `hand`: "Yes, you have to record your working time in the HR portal every day. [1]"
  Only the way has changed.

**The Railcard:** "Is my Railcard reimbursed?" has no answer in the handbook, the right answer is "That is not in the
handbook." With `hand`, `wider` lets two sections through, `Rail and Air` at place 1 and `Parking and Bicycles` at
place 7, and the answer is "Standard class rail travel is reimbursed in full. [1]", wrong. With `narrow` the question
goes to the fallback with the first three hits, and the answer is right: "That is not in the handbook." That is the
"better 1" for the answers. More on the Railcard in section 5.

**The time:** on average a question takes 2.7 seconds with both variants, at most 3 instead of 4 model calls. The
questions of the group `missing` save most, 3.5 → 3.0 seconds. They now need three calls instead of four: grade,
rephrase, grade. The one that drops out has the longest prompt, `wider` with ten chunks. But per run it is 137 instead
of 133 calls, more, not fewer. The 7 questions that already ended in the fallback with `hand` save one call each. The
11 questions that were done after `wider` with `hand` needed two calls there and need three now, whether they end in
the fallback or through `new`. So 133 − 7 + 11 = 137.

**The bootstrap** says "may be chance" for search and answer, for the search only just: the range reaches up to
+0.00. It looks at all questions together, and one worse among 84 in the search, one worse and one better among 101
in the answers do not stand out from chance. Clearer is the line "known misses": 2 of 4 → 1 of 4. It is the same
question in both runs, and in its messages you see which step is missing: `wider`. That is what we built CRAG for.

What the measurement shows:
- `wider` brings the gain with the known misses. The commuter benefit is rescued only by `wider`, the second one,
  WhatsApp, the rephrasing rescues without `wider` as well.
- `wider` also costs a right answer, the Railcard: its loose check lets through a section that only roughly fits.
- Without `wider`, CRAG is not even cheaper here: 137 instead of 133 calls per run, on average the same 2.7 seconds.
  `wider` stays. How to keep the rescue and still get rid of the mistake with the Railcard, see section 5.

## 4. Extra: same words, straight to the fallback

In `graph.py`, `after_rephrase` gets a second condition:

```python
def after_rephrase(s):
    """Search once more with the new question. If there is none or the same, fall back."""
    if not s["search_question"] or s["search_question"] == s["question"]:  # exercise: same words
        return "fallback"
    return "search"
```

The list of targets stays `["search", "fallback"]`, because there is no new target.

In `measure.py`, before `find_for`, the sum per run:

```python
def sums(runs):
    """Per run the sum of the model calls for checking, for example "133, 133"."""
    return ", ".join(str(sum(e["calls"] for e in run)) for run in runs)
```

And in `compare` one line below the number of runs. The `\n` at the end moves into the new line:

```python
    print(f"{a}: {len(without)} runs, {b}: {len(with_)} runs")
    print(f"Model calls for checking per run: {a} {sums(without)}; {b} {sums(with_)}\n")
```

Before that I moved the old runs `graph` into `measurements/before-extra/`, as in the tip. Then `run graph` and
`compare hand graph`, shortened:

```text
hand: 3 runs, graph: 1 runs
Model calls for checking per run: hand 133, 133, 133; graph 133
…
Model calls for checking per question: mean 1.3, at most 4
Seconds per question: mean 2.6, at most 3.9

search: better 0  worse 0  wobbles 0  same 84
  by majority 0.98 -> 0.98: 95 % between +0.00 and +0.00, no difference

answer: better 0  worse 0  wobbles 0  same 101
  by majority 0.86 -> 0.86: 95 % between +0.00 and +0.00, no difference
```

What the measurement shows:
- The new question was never word for word the same. In all 7 fallbacks of the run the model rewrote the question in
  the formal language of a handbook, "Can I bring my dog to the office?" became "Is it permissible to bring a pet into
  the workplace?". In the two runs `narrow`, too, none of the 18 new questions per run was the same as the old one.
- So not a single call is saved: 133 per run, as with `hand`. All 101 results are the same as with `hand`: answer, way
  and sources. The 2.6 instead of 2.7 seconds on average is the scatter of the time measurement, not the shortcut: it
  never took effect.
- Is it worth it? No. The shortcut does no harm, but it only catches questions that are the same character for
  character, and our model does not produce those. The idea sounded good, the measurement shows that it brings
  nothing here. Measure instead of guess.

I also checked the solution with 39 tests, without models; search and check were played. For `graph_narrow.py`:
nodes and Mermaid without `wider`, fits at once, without `wider` straight to rephrasing, graded against the original
question, fallback after the second search and without a new question. For the extra: same words, different and
empty, the saved search and check, `graph.py` otherwise unchanged and `wider` still there. For `measure.py`: the
variant in `CODE`, `find_for` and `run`, an unknown variant, the sums and their line in `compare`, and that `narrow`
does not mix with other runs. As a counter-check I built in five mistakes: no condition for the same words, `narrow`
checks loosely instead of strictly, `find_for` always takes `graph.py`, `compare` without the sums, the second check
against the new instead of the original question. Each time between one and seven tests failed, without the mistakes
all 39 passed.

## 5. Something to think about: the Railcard

In the run `hand` the messages for this question are:

```text
grade: none of the three fits
wider: fits at place 1, 7
```

The sources are [1] `travel.md#Rail and Air` and [2] `office.md#Parking and Bicycles`, the answer is "Standard class
rail travel is reimbursed in full. [1]". The handbook says nothing about a Railcard. The right answer is "That is not
in the handbook.", and without CRAG the assistant gives it.

Why is that? Three steps let the mistake through:
1. The loose check in `wider` takes both sections. The topic roughly fits, rail travel and tickets. But `Rail and Air`
   covers business trips, `Parking and Bicycles` the season ticket for the way to work, and neither mentions a
   Railcard. The check is loose so that it lets through hits with other words. Here it lets through too much.
2. The answer model takes the sentence from [1] and sets `in_handbook` to true. According to the prompt it may only
   do that if the evidence covers exactly the thing asked about.
3. The evidence check from 6.3 only checks whether each piece of evidence is in the sources word for word. It is.
   Whether the source answers the question, it does not check.

Which step could prevent it? I tried that out in a sample. The four answer trials ran on the Railcard, twice each with
temperature 0, and came out the same both times. The strict check ran once, on the first ten hits of the Railcard and
of the two known misses that `wider` rescues, the commuter benefit and WhatsApp. This is not a measurement over the
test set:

| Trial | Result |
|---|---|
| answer with [1] Rail and Air, [2] Parking and Bicycles, as in the run | "Standard class rail travel is reimbursed in full. [1]", wrong |
| the same two chunks, reversed | "That is not in the handbook.", right |
| only Rail and Air | "That is not in the handbook.", right |
| only Parking and Bicycles | "That is not in the handbook.", right |
| check strictly instead of loosely in `wider` | Railcard: none of the ten fits. Commuter benefit: none fits. WhatsApp: place 5 fits |

What the sample shows:
- Neither section on its own leads to the mistake, only the two together, and only in this order. Reversing them is
  no fix: the order comes from the search, and nobody knows beforehand which order the model copes with. It shows how
  unsure the model is with sources that only roughly fit.
- If only one of the two arrives at the answer, the answer is right. So the mistake is easiest to catch before
  answering, in the loose check.
- But simply checking strictly does not help either. Then none of the ten fits for the Railcard, and it would go on to
  rephrasing as with `narrow`, where "That is not in the handbook." came at the end. That would be right, but the
  commuter benefit would no longer be rescued.

So what is wanted is a check between strict and loose. Whoever builds it then measures it as a variant of its own over
the whole test set, because it also changes the other rescues. Another way: a check after answering, whether the
answer answers the question at all. Self-RAG from the outlook of the lesson asks itself something similar. There the
specially trained model does it while answering, for us it costs one more model call per question.

You can recreate the four answer trials. Save these lines in the folder of the lesson, for example as `probe.py`, and
run them with `uv run python probe.py`:

```python
from assistant import Assistant, numbered
from rerank import CANDIDATES

question = "Is my Railcard reimbursed?"
a = Assistant()
ranked = a.find(question, count=CANDIDATES)  # the first ten
print([c.provenance for c in ranked])
for chunks in ([ranked[0], ranked[6]], [ranked[6], ranked[0]], [ranked[0]], [ranked[6]]):
    print(a.decide(question, numbered(chunks))[0])
```

For us "Rail and Air" is at place 1 and "Parking and Bicycles" at place 7, so `ranked[0]` and `ranked[6]`. The first
line of the output shows you whether that is the same for you. Otherwise take the places from your list.
