# Solution 8.5

Computed on 21 December 2026 with the runs of the measurement in the video (three runs each of `rag` and `cag`),
locally with `qwen3:8b` and a context of 4,096 tokens. Your numbers can differ a little if you take other runs.

## 1. The function `cag_first`

Below `question_first` in `cag.py`, plus `NOT_THERE` from `assistant` at the top and
`from graph import build_graph, find_in_graph`:

```python
def cag_first(assistant, graph, question, sources):
    """Exercise: first the whole handbook, on "not in the handbook" the search as in 7.4."""
    text, _, _, _ = answer(assistant, question, sources)
    if text != NOT_THERE:
        return text, "cag"
    chunks, _ = find_in_graph(graph, question)
    text, _ = assistant.decide(question, numbered(chunks))
    return text, "search"
```

What is in it:
- `answer` returns four values: text, seconds, tokens, and of those the ones from the cache. We only need the text;
  the underscores take the rest.
- If `NOT_THERE` comes, `find_in_graph` asks the graph from 7.4: search, grade, if needed look wider or rephrase.
  `decide` then answers with the chunks found, with the same check of the evidence as always.
- Both steps call `decide`. So a text that is not `NOT_THERE` has passed the check of the evidence.

In `main` the switch and the second loop:

```python
    parser.add_argument("--then-search", action="store_true", help="exercise: otherwise search")
    ...
    assistant = Assistant(args.role, with_search=args.then_search)
    graph = build_graph(assistant) if args.then_search else None
    ...
    for question in args.questions:
        if args.then_search:
            text, way = cag_first(assistant, graph, question, sources)
            print(f"\nQuestion: {question}\n  Way: {way}\n  Answer: {text}")
            continue
        ...
```

What matters is `Assistant(args.role, …)`: with the search, the permissions for the second step come from the
assistant, as in 5.2. `handbook(args.role)` handles them for the first. Both must get the same role.

For us, with `uv run python cag.py --then-search "When are core hours?" "Is there a commuter benefit?"
"I clicked a link in a suspicious email. What now?"` (the second answer wrapped here, in the terminal it is one
line):

```text
Question: When are core hours?
  Way: cag
  Answer: Core hours are between 10:00 and 15:00. On Fridays core hours end at 13:00.

Question: Is there a commuter benefit?
  Way: search
  Answer: Yes, there is a commuter benefit in Bristol where employees get £50 a month towards a bus or rail
          season ticket. [1]

Question: I clicked a link in a suspicious email. What now?
  Way: search
  Answer: If you have already clicked a link, call the IT emergency number straight away. [1]
```

In between, the graph writes its steps as in 7.4: for the second question "grade: none of the three fits", then
"wider: fits at place 9", for the third "grade: fits". CAG answers core hours itself, the other two questions go to
the search, and both answers are there now. In all three runs of the measurement CAG had said "not in the handbook"
to both, with the whole handbook in the prompt. Read the second answer closely anyway: the handbook does not use the
words "commuter benefit". It says that in Bristol there is no staff parking, but you get £50 a month towards a bus
or rail season ticket. The answer keeps to that and names Bristol. For someone in Leeds the "Yes" would be wrong:
there are parking spaces there, but no money. The third answer is the sentence from the handbook, word for word.

## 2. Both orders from the runs

In `measure.py`, next to `compare`. `combine` builds one run from two:

```python
def combine(first, second):
    """Exercise: one run from two. The row of the first, on NOT_THERE the one of the second."""
    rows = {e["id"]: e for e in second}
    run = []
    for e in first:
        if e["id"] == "warm_up" or "error" in e:
            continue
        s = rows.get(e["id"], {})
        if e["text"] == NOT_THERE and "text" in s:
            run.append({**s, "seconds": e["seconds"] + s["seconds"], "second": True})
        else:
            run.append({**e, "second": False})
    return run
```

- The row `warm_up` has no text, and error rows have no answer. We leave out both.
- `{**s, "seconds": …}` copies the row of the second way with its scores and only replaces the seconds: whoever
  switches has waited for both steps.
- `"text" in s`: if the case is missing in the second run or has an error there, it stays with the first.

`against` is `compare` with names of its own, and `report_combined` works everything out. Like `compare`, `against`
only takes the cases that have a value in both ways:

```python
def against(name, a, b, ids):
    """As compare, only with names of its own."""
    ids = [i for i in ids if i in a and i in b]  # without cases that only had errors
    if not ids:
        return print(f"{name}: no cases")
    old = [majority(a[i]) for i in ids]
    new = [majority(b[i]) for i in ids]
    low, high = bootstrap(old, new)
    better = [i for i in ids if majority(b[i]) and not majority(a[i])]
    worse = [i for i in ids if majority(a[i]) and not majority(b[i])]
    print(f"{name}: {sum(old)} → {sum(new)} of {len(ids)}; difference 95% between "
          f"{low:+.2f} and {high:+.2f}; better {better}, worse {worse}")


def report_combined():
    rag, cag = read_runs("rag"), read_runs("cag")
    if not rag or not cag:
        return print("Exercise: runs for rag and cag are missing")
    ways = {"RAG": rag, "CAG": cag,
            "CAG first": [combine(c, r) for r, c in zip(rag, cag)],
            "RAG first": [combine(r, c) for r, c in zip(rag, cag)]}
    cases = single_questions()
    with_source = [c["id"] for c in cases if c["sources"]]
    without_source = [c["id"] for c in cases if not c["sources"]]
    print(f"== Exercise: both orders ({len(ways['CAG first'])} runs, by majority)")
    for name, runs in ways.items():
        values = per_case(runs, "answer")
        times = [e["seconds"] for run in runs for e in run
                 if e["id"] != "warm_up" and "seconds" in e]
        second = sum(e.get("second", False) for run in runs for e in run)
        print(f"{name:<10}with source {share(values, with_source)}, without source "
              f"{share(values, without_source)}, seconds per question {np.mean(times):.1f}, "
              f"second step {second / len(runs):.1f} times per run")
    for name in ("CAG first", "RAG first"):
        for before in ("RAG", "CAG"):
            for group, ids in (("with source", with_source), ("without source", without_source)):
                against(f"{before} → {name}, {group}", per_case(ways[before], "answer"),
                        per_case(ways[name], "answer"), ids)
```

You know `zip` from 4.1: it puts two lists side by side, first run 1 of RAG with run 1 of CAG, then the second ones,
then the third ones. In `main`, `report_combined` goes into the loop of the reports:

```python
    for part in (report_a, report_b, report_c, report_time, report_combined):
        part()
```

The output for us (the lines with the cases shortened):

```text
== Exercise: both orders (3 runs, by majority)
RAG       with source 72/84, without source 15/17, seconds per question 2.9, second step 0.0 times per run
CAG       with source 69/84, without source 17/17, seconds per question 1.7, second step 0.0 times per run
CAG first with source 74/84, without source 15/17, seconds per question 2.4, second step 27.0 times per run
RAG first with source 73/84, without source 15/17, seconds per question 3.1, second step 18.0 times per run
RAG → CAG first, with source: 72 → 74 of 84; difference 95% between -0.04 and +0.10; better [5 cases], worse [3 cases]
RAG → CAG first, without source: 15 → 15 of 17; difference 95% between +0.00 and +0.00; better [], worse []
CAG → CAG first, with source: 69 → 74 of 84; difference 95% between +0.01 and +0.12; better [5 cases], worse []
CAG → CAG first, without source: 17 → 15 of 17; difference 95% between -0.29 and +0.00; better [], worse [2 cases]
RAG → RAG first, with source: 72 → 73 of 84; difference 95% between +0.00 and +0.04; better ['q068'], worse []
RAG → RAG first, without source: 15 → 15 of 17; difference 95% between +0.00 and +0.00; better [], worse []
CAG → RAG first, with source: 69 → 73 of 84; difference 95% between -0.04 and +0.13; better [8 cases], worse [4 cases]
CAG → RAG first, without source: 17 → 15 of 17; difference 95% between -0.29 and +0.00; better [], worse [2 cases]
```

What that means:
- Both orders get more questions with a source right than either way alone: **CAG first** 74 of 84, **RAG first**
  73, RAG alone 72, CAG alone 69. Against RAG neither is a sure gain: the range reaches zero or goes below it. Against
  CAG alone only CAG first is surely better (+0.01 to +0.12). It wins the five questions where CAG said "not in the
  handbook" and the search was right, two of them from task 1, and loses none. RAG first wins eight against CAG
  alone, but loses four, and its range starts below zero.
- **CAG first** switches to the search 27 times per run, **RAG first** to the whole handbook 18 times. A question
  takes 2.4 seconds with CAG first and 3.1 with RAG first, against 2.9 with RAG alone and 1.7 with CAG alone. So CAG
  first stays faster than RAG alone despite its 27 switches, because its first step is so quick; RAG first is a
  little slower than RAG alone.
- With a source, CAG first loses three cases that RAG alone had right (q008, q058, q074): there CAG answers, only
  worse, so the search never gets its turn. The hotel for the conference in Edinburgh comes without the £150, the two
  weeks off get the steps for requesting leave instead of "two weeks in advance", and the personal email password
  gets the rule about sharing login details by email.

## 3. Questions to think about

- **Questions without a source.** For them "not in the handbook" is right. The second step can only do harm there:
  it runs exactly when the first was right, and every answer it finds is wrong. For us CAG first switches for all 17
  of them, 17 of its 27 switches, and loses q080 and q083 against CAG alone: the search answers the questions about a
  Railcard and about working from a café, which CAG had rightly refused. RAG first loses nothing against RAG alone,
  because its second step, CAG, said "not in the handbook" to all 15 it got. Neither order wins anything there.
- **Time.** For us CAG first, at 2.4 seconds per question, is faster than RAG alone (2.9), and RAG first, at 3.1, a
  little slower. In the cloud every token in the prompt costs money, from the cache only a fraction, but not nothing.
  CAG first sends the whole handbook with every question, about 2,300 tokens; RAG first only three chunks, about 280
  tokens in the last call, and the whole handbook only on "not there", for us 18 times out of 101.
- **Permissions and quarantine.** In the first step the chunks come from `handbook(role)`: the role filter and the
  quarantine work there. In the second they come from the search: the filter works in Qdrant as in 5.2, and the
  chunks in quarantine are not in the index in the first place (5.3). Both steps hold, as long as both get the same
  role.
