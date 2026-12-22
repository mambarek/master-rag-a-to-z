# Solution 8.3

Measured on 22 December 2026 with qwen3:8b locally via Ollama, thinking off, temperature 0, with
`knowledge_graph.jsonl` from the repository (the extraction from the video). Every question with every route ten
times; all ten answers were the same each time. Nothing else was computing during the runs.

## 1. The function `kind_in_question`

At the top, `re` joins the imports, and from `typing` also `get_args`:

```python
import re
...
from typing import Literal, get_args
```

Below `EntitySearch` the new function, plus a small dictionary:

```python
# The pattern below does not recognize this plural by itself.
PLURAL = {"Person": "People"}


def kind_in_question(question):
    """Exercise: the kind from KINDS that the question names, singular or plural; else None.
    Word boundaries at both ends, so that "information" does not count as "Form" and
    "personal" not as "Person"."""
    for kind in get_args(KINDS):
        spellings = "|".join(re.escape(s) for s in (kind, PLURAL.get(kind, kind)))
        if re.search(rf"\b({spellings})(s|es)?\b", question, re.IGNORECASE):
            return kind
    return None
```

What is in it:
- `get_args(KINDS)` returns the ten allowed words as a tuple, in the order from the code.
- The pattern has three parts. At the front `\b`: the word starts here. In the middle the kind itself or its plural
  from the dictionary. Then one of the endings `s` or `es`, which may also be missing (`?`): "Form" becomes "forms",
  "Process" becomes "processes". At the back `\b` again: the word ends here.
- The two `\b` are the protection. In "information" there is an "n" in front of "form", so no word boundary; in
  "personal" an "a" comes after "person". In the same way "platform" and "formal" do not count.
- `re.escape` protects characters that have a meaning in regular expressions. None of our ten words has one, but this
  way the function stays right if someone extends the list.
- `re.IGNORECASE`: upper and lower case count the same, so "which forms" works too.
- If a question names two kinds, the one that comes first in `KINDS` wins. That is enough for the exercise; more on
  this in the questions to think about.

## 2. The function `by_kind`

```python
def by_kind(knowledge_graph, question, ids):
    """Exercise: if the question names a kind, the sections of all nodes of this kind,
    sorted as in the corpus; otherwise an empty list."""
    kind = kind_in_question(question)
    if kind is None:
        return []
    hits = {k for _, data in knowledge_graph.nodes(data=True) if data["kind"] == kind
            for k in data["sections"]}
    return [k for k in ids if k in hits]
```

- The line from part 3 is in the set comprehension: all nodes of the kind, and of each one all its sections. A set,
  because the same section can come up with several forms.
- The last line brings the sections into the order of the corpus. A set has no fixed order; without this line the
  context could look different in every run.

## 3. The route "kind"

In `Routes.sections`, before the line with `self.entities.local`:

```python
        if route == "kind":  # exercise: all sections of the nodes of this kind
            return by_kind(self.entities.knowledge_graph, question, list(self.texts)), []
```

And `ROUTES` gets `"kind"` at the end:

```python
ROUTES = ("vector5", "vector10", "vector_same", "local", "vector5_local", "global",
          "everything", "oracle", "kind")
```

Because the choices of `--route` are built from `ROUTES`, the terminal knows the new route at once.

A note in case you want to measure: `measure.py` takes all routes from `ROUTES` and keeps the checksum of
`knowledge_graph.py` in every run. If you mix earlier runs with new ones, `summarize` stops with "Runs not comparable:
md5 of knowledge_graph.py differs". In that case make three new runs in a folder of their own.

## 4. What comes out

To count against, I first wrote down what is in the handbook:
- **Five forms:** F-17 (claiming courses and travel expenses), F-22 (orders over £500), F-23 (new supplier), F-24
  (working from abroad in the EU), F-31 (training leave).
- **Twelve deadlines you have to keep yourself:** record your working time at the latest on the following working
  day; approval for working from abroad four weeks before; book a desk at most two weeks in advance and check in by
  10:00; register guests one day in advance; request leave two weeks in advance; remaining leave until 31 March;
  report sick on the first day by 09:00, a fit note from the fourth day; training leave six weeks in advance; parental
  leave seven weeks before; register trips abroad two weeks in advance; receipts within four weeks; the learning
  budget expires at the end of the year.
- **Eleven amounts in pounds:** 1,500 learning budget, 500 for courses, 500 for orders, 300 allowance for a chair and
  a desk, 150 and 120 for a hotel, 60 hospitality, 50 towards a season ticket, 28 and 14 meal allowance, 15
  replacement card.

| Question | Route | Sections | found | also in the answer |
|---|---|---|---|---|
| Which forms are there in the handbook? | local | 2 | 1 of 5 | – |
| | vector10 | 10 | 4 of 5, F-24 missing | – |
| | kind | 17 | 5 of 5 | – |
| Which deadlines do I need to know? | vector10 | 10 | 6 of 12 | 1 deadline for others |
| | kind | 15 | 9 of 12 | the sick child by 09:00 (right, an extra); 2 points without a deadline; training leave twice |
| Which amounts does the handbook mention? | vector10 | 10 | 10 of 11 | – |
| | kind | 27 | 10 of 11 | "£30" three times, wrong; the list twice |

"A deadline for others" means: right, but not yours. Here it is the delivery of a laptop, which usually takes ten
working days. The handbook has more of these: Accounts pays invoices within 30 days, your team lead decides on leave
within five working days, IT approves software in up to five working days.

**Forms: the new route wins.** All five forms are in the graph with the kind "Form", so `kind` finds all five. The
vector search with ten hits misses F-24, because the section on working from abroad is not similar enough to the
question. But eleven of the 17 sections are superfluous. They come from nodes that the model also called "Form":
among them the fit note, the receipt, the notice, the course and the conference, even first class rail travel and
flights within the UK. Here that does no harm; the answer stays right. What each form is for, the answer does not
say; the question did not ask for that either.

**Deadlines: the new route wins here too, partly by luck.** `kind` finds nine of twelve, the vector search six. The
vector search does not get the sections on working from abroad, visitors, parental leave and the learning budget,
and it leaves out sickness and 31 March, although both sections are in its context. `kind` misses three: the four
weeks for receipts, because that deadline is a "Rule" in the graph (more on this in the first question below);
31 March, although its node is a "Deadline" and its section is in the context; and the learning budget, where the
answer says "not specified", although "Unused budget expires at the end of the year" is in the context. And one of
the nine is luck: the section on time recording comes in only through a node that the merging got wrong, also below.
Conversely, four of the 15 sections hold no deadline of yours. They come from nodes like "weekdays" (opening hours)
or "december" (deliveries), which the model also called "Deadline"; the answer ignores them. The sick child by 09:00
is right; it is the same deadline as for your own sickness, so it is not on my list. The rest is filler: working from
abroad outside the EU ("not possible") and the learning budget are points without a deadline, and the training leave
comes twice.

**Amounts: the same count, but more text and a mistake.** Both answers are only a list of numbers, without what each
one is for. I count a number as found if it is in the list, so £500 stands for courses and orders alike. Then both
routes find ten of eleven. The vector search misses the £50 towards a season ticket, because the section on parking
is not among its ten. `kind` misses the £1,500 of the learning budget: the model called "learning budget" an
"Amount" in its own section but a "Tool" in two others, and the most frequent kind wins. For that, `kind` gives the
model 27 of 41 sections, two thirds of the handbook, and the model makes a mistake right away: "£30", three times.
There is no £30 in the handbook, only 30 days of leave, 30 days for invoices and a break of 30 minutes. And the
whole list comes twice.

What you take away from this: a route by kind is exactly as good as the kinds in the graph. Where they are right, as
with the forms and most deadlines, it beats the vector search. Where one is wrong, the route loses exactly that
thing: the four weeks for receipts are a "Rule", the learning budget is a "Tool". And the more sections a kind
collects, the more text the model reads, and the more room there is for mistakes like the £30.

## 5. Questions to think about

**A deadline is in the graph as a "Rule".** Then your route does not find it. The search by kind is exactly as good as
the kinds the model assigned, and in part 2 you saw that it gets them wrong at times. In our graph the deadline for
receipts is a node "deadline" with the kind "Rule". So the section on claiming expenses never reaches the route
`kind`, and the four weeks are missing from its answer. The deadline for time recording, "following working day", is
even a "Place". Its section came in only by chance: at 0.85, "six weeks" from training leave and "six hours" from the
break rule became one node. It has one vote for "Deadline" and one for "Amount", and on a tie the kind seen first
wins, here "Deadline" from training leave. So this node brings the section on time recording along. Remedies: check
the kinds by hand after the extraction, have the kind confirmed in a second call, or combine the route with the vector
search like `vector5_local`.

**Too many sections for the context.** The kind "Amount" has the most sections: 27 of 41. Then come "Tool" with 26
and "Role" with 23. Our window has 4,096 tokens, and the whole handbook needs about 2,000; so with us it still fits.
With a large handbook it is no longer enough. Then you can sort the sections by their similarity to the question and
take only as many as fit; or use map-reduce as in the global search: ask each part on its own, then merge; or ask
back which forms exactly are meant. And even with us, the amounts show: more text also gives the model more
opportunity for mistakes.

**When this route, when the vector search?** If the question names a whole kind, mostly in the plural and with
"which" or "all", the vector search with a few hits cannot deliver everything in principle. For all other questions,
the vector search stays better; measurement A shows that. With the 104 cases from 7.5, the vector search with ten hits
delivers the right sections 103 times, the local search only 81 times, and the vector search with just as many
sections as the local search still 87 times. And even with "which" questions the route only helps if the kinds in
the graph are right; check that on a few samples before you rely on it. The decision can be made by a router as in
8.2: first `kind_in_question`, which costs no call of the model; if it returns a kind, the assistant takes this route,
otherwise the vector search. A router with the model as in 7.5 also recognizes questions that describe a kind in other
words ("Which papers do I have to fill in?"), but costs one more call.
