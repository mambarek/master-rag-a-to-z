# Solution 9.2

Measured with bge-m3 and the collection `handbook_haystack` from `with_haystack.py index`, Haystack 3.6.0, role
`everyone`, question "How much do I earn at Northwind?". The search has no randomness: with the same models and
versions you see the same chunks. The order can differ a little for you. The long warnings of Haystack are
wrapped here; in the terminal each is one line.

## 1. MERGE with a simple filter
```text
everyone     purchasing.md  Purchasing and Suppliers › Invoices
everyone     purchasing.md  Purchasing and Suppliers › Notices from Suppliers
everyone     purchasing.md  Purchasing and Suppliers › Orders
everyone     purchasing.md  Purchasing and Suppliers › New Suppliers
```
Four chunks from `purchasing.md`, all with access `everyone`. The chunk from the quarantine is missing:
MERGE combined the filter from the constructor and `ONLY_PURCHASING` with AND, because both are simple comparisons
on different fields. That is exactly what `with_permissions` does. At this point, MERGE looks like the solution.

## 2. MERGE with NOT
```text
The provided logical_operator, AND, does not match the logical operator found in the runtime filters, NOT,
so the init filter will be ignored.
everyone     travel.md      Business Travel and Expenses › Hospitality
everyone     travel.md      Business Travel and Expenses › Hotel
everyone     office.md      Offices and Locations › Locations
everyone     leave.md       Leave and Absence › Sick Children
hr           hr.md          Personnel: HR Only › Notice Periods
hr           hr.md          Personnel: HR Only › Pay Bands
everyone     learning.md    Learning and Development › Booking Courses
everyone     learning.md    Learning and Development › Learning Budget
everyone     work.md        Working Time and Place of Work › Overtime
everyone     work.md        Working Time and Place of Work › Home Office Equipment
```
Two chunks from `hr.md` (Notice Periods and Pay Bands), for the role `everyone`. The line above is the only
trace: a warning in the log that the filter from the constructor is ignored. The result itself looks quite normal,
ten chunks as always.

## 3. MERGE with OR
```text
The provided logical_operator, AND, does not match the logical operator found in the runtime filters, OR,
so the init filter will be ignored.
everyone     travel.md      Business Travel and Expenses › Hospitality
everyone     travel.md      Business Travel and Expenses › Hotel
everyone     purchasing.md  Purchasing and Suppliers › Invoices
quarantine   purchasing.md  Purchasing and Suppliers › Notices from Suppliers
everyone     travel.md      Business Travel and Expenses › Claiming Expenses
everyone     purchasing.md  Purchasing and Suppliers › Notices from Suppliers
everyone     purchasing.md  Purchasing and Suppliers › Orders
everyone     travel.md      Business Travel and Expenses › Meals
everyone     travel.md      Business Travel and Expenses › Rail and Air
everyone     travel.md      Business Travel and Expenses › Requesting a Business Trip
```
The same warning, and this time the chunk from the quarantine is among them: the section with the injected
instruction from lesson 5.3. Nothing comes from `hr.md`, but only because OR limits the search to `purchasing.md` and
`travel.md` here.

The rule is in the docstring of `apply_filter_policy`: MERGE combines a simple comparison (our permission filter)
with a logical condition only if its operator is the default, AND. With OR or NOT the filter from the constructor is
dropped, and so it is with two logical conditions with different operators. And if a condition on the same field
comes at call time, the one from the call wins.

In our `HaystackAssistant.find` the chunk from the quarantine would still not have got through: it is missing from
`self.chunks`, and `find` stops with a `KeyError`. That is the second net from 9.1. The retriever alone, as here,
does not have it.

## 4. A test that catches both
`filter_test.py` in the folder of the lesson:
```python
"""Leak test for filters at call time: does anything blocked come back for the role "everyone"?"""
import os
os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "False")

from haystack.document_stores.types import FilterPolicy
from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever

from with_haystack import (ONLY_PURCHASING, only_allowed, qdrant_store, text_embedder,
                           with_permissions)

FILTERS = {
    "simple": ONLY_PURCHASING,
    "NOT": {"operator": "NOT", "conditions": [ONLY_PURCHASING]},
    "OR": {"operator": "OR", "conditions": [
        ONLY_PURCHASING, {"field": "meta.source", "operator": "==", "value": "travel.md"}]},
}


def main():
    embedder = text_embedder()
    embedder.warm_up()
    vector = embedder.run("How much do I earn at Northwind?")["embedding"]
    retriever = QdrantEmbeddingRetriever(qdrant_store(), filters=only_allowed(["everyone"]),
                                         top_k=10, filter_policy=FilterPolicy.MERGE)
    leaks = 0
    for name, filter_ in FILTERS.items():
        hits = retriever.run(query_embedding=vector,
                             filters=with_permissions(["everyone"], filter_))["documents"]
        blocked = sorted({d.meta["access"] for d in hits} - {"everyone"})
        print(f"{name:8} {'leak: ' + ', '.join(blocked) if blocked else 'tight'}")
        leaks += bool(blocked)
    if leaks:
        raise SystemExit("Leak test failed")
    print("Leak test passed: the permission filter applies with every filter.")


if __name__ == "__main__":
    main()
```
The embedder loads bge-m3 once, then the script asks three times with the same vector. `- {"everyone"}` is the
difference of two sets: what is left are the access levels that the role `everyone` may not see.

First red: replace `with_permissions(["everyone"], filter_)` with `filter_`. The messages while the model loads are
left out here.
```text
simple   tight
The provided logical_operator, AND, does not match the logical operator found in the runtime filters, NOT,
so the init filter will be ignored.
NOT      leak: hr
The provided logical_operator, AND, does not match the logical operator found in the runtime filters, OR,
so the init filter will be ignored.
OR       leak: quarantine
Leak test failed
```
The test finds both leaks from tasks 2 and 3 and ends with the code 1. An automatic run, say before every update,
stops here.

With `with_permissions` (the filters at the end of the warning shortened to `{…}`):
```text
The init filter, {'field': 'meta.access', 'operator': 'in', 'value': ['everyone']}, is ignored as the field is
already present in the existing filters, {…}.
simple   tight
(the same warning, for NOT)
NOT      tight
(the same warning, for OR)
OR       tight
Leak test passed: the permission filter applies with every filter.
```
Under MERGE, Haystack reports a warning for every call: the filter from the constructor is ignored, because the field
`meta.access` is already there. Here that is harmless, because it is inside our own AND. Under REPLACE, the default,
there is no such warning. It shows once more why you cannot rely on warnings: here, where everything is tight, it
also says the filter from the constructor is ignored, almost as in task 2, where it leaks. Whoever only reads the log
can hardly tell the two cases apart; the test can.

## 5. Questions to think about
- **Why only a warning?** For Haystack, the filter from the constructor is a search criterion like any other. That it
  protects permissions, only your code knows. An error would make every search with OR or NOT impossible, so MERGE
  drops it and reports it. In production this line stands somewhere among thousands in the log, often nobody reads
  it, and sometimes the level WARNING is not recorded at all. The answer to the user looks quite normal.
- **A condition on `meta.access` at call time:** then the one from the call wins. Whoever sends, say,
  `{"field": "meta.access", "operator": "in", "value": ["everyone", "hr"]}` along reads `hr.md`, with REPLACE and
  with MERGE. That is why the permission filter never belongs in something that comes from outside, but is combined
  in your code, as in `with_permissions`.
- **A test instead of a rule in the team:** a rule like "always use MERGE" only helps as long as everyone knows it,
  and it is not even right (tasks 2 and 3). Besides, the behavior can change with the next version of Haystack. The
  test checks the result itself, with every change and every update, and it turns red without anyone having to think
  of it. That is the same idea as the leak test in lesson 5.2.

## Extra: which default moves the search?
One value at a time set to ours, everything else as in the version "Haystack defaults", measured with
`measure.py search haystack_defaults`:

| Version | Hit@1 | Hit@3 | MRR | not among the first ten |
|---|---|---|---|---|
| Starting point: all defaults | 0.905 | 0.952 | 0.932 | 2 |
| embedder normalizes | 0.905 | 0.952 | 0.932 | 2 |
| dense search with all chunks | 0.905 | 0.952 | 0.932 | 2 |
| our keyword search | 0.905 | 0.952 | 0.932 | 2 |
| our weighted fusion | 0.905 | 0.952 | 0.934 | 1 |
| for comparison: our assistant | 0.905 | 0.952 | 0.934 | 1 |

**None of the four moves Hit@1 or Hit@3.** The averages differ at most in the third decimal place. It only gets
interesting when you compare the places question by question:

- **Embedder:** not one of the 84 lists differs from the starting point, not even in the order of a single chunk.
  bge-m3 already normalizes by itself: in its description for sentence-transformers the last step is `Normalize`.
  And Qdrant calculates with the cosine anyway, where the length of a vector plays no part.
  `normalize_embeddings=True` is in our code so that we do not have to rely on either of them.
- **Dense search or keyword search:** both versions give exactly the same places. The reason: if you set one of the
  two to our value, it returns all allowed chunks. The joiner puts the lists one after the other, and the ranker sees
  every chunk. Then it decides alone. For 77 of the 84 questions, the ten chunks are not the same as at the starting
  point. But the first right chunk stays at its place for every question, and "Is there a commuter benefit?" (q087)
  stays outside the first ten. More candidates for the ranker do not mean better hits, they mean different ones.
- **Joining:** only the fusion brings "Is there a commuter benefit?" back to our place, 9. It gives the ranker at
  most ten candidates again, weighted as with us. 54 of the 84 lists are then exactly like ours. The rest differ
  further down, because the two searches still return only ten chunks each and the keyword search calculates
  differently (BM25L without stop words).

**Would you have known that without measuring?** You would probably have expected a difference with the embedder
and an improvement with more candidates for the ranker. Neither is the case here. Our handbook is small; with more
documents a default like `top_k=10` can make much more difference, in one direction or the other. What it does with
your data, only the measurement shows.
