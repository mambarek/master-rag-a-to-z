# Exercise 9.2: Who wins with the filter?

In the video you saw the leak: a filter at call time ("only `purchasing.md`") replaces the permission filter from the
constructor in Haystack, and the chunk from the quarantine comes back. `with_permissions` combines both itself with
AND. Haystack also offers a built-in setting for this: `filter_policy=FilterPolicy.MERGE`. Is that the solution? Guess
first, and write your guess down.

The exercise needs no language model, only bge-m3 and Qdrant, and runs in a few minutes.

Preparation:
1. The extra `haystack-dspy` is installed (README), Qdrant is running, the collection of Haystack is there:
   ```bash
   uv run python with_haystack.py index
   ```
2. In the folder of the lesson, open a Python console with `uv run python` and build a retriever with MERGE. The first
   line keeps Haystack off the internet, as in `with_haystack.py`:
   ```python
   import os; os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "False")
   from haystack.document_stores.types import FilterPolicy
   from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
   from with_haystack import ONLY_PURCHASING, only_allowed, qdrant_store, text_embedder, with_permissions

   store = qdrant_store()
   embedder = text_embedder()
   embedder.warm_up()
   vector = embedder.run("How much do I earn at Northwind?")["embedding"]
   retriever = QdrantEmbeddingRetriever(store, filters=only_allowed(["everyone"]), top_k=10,
                                        filter_policy=FilterPolicy.MERGE)

   def show(filter_):
       for d in retriever.run(query_embedding=vector, filters=filter_)["documents"]:
           print(f"{d.meta['access']:<12} {d.meta['source']:<14} {d.meta['provenance']}")
   ```

Tasks:
1. **MERGE with a simple filter.** Call `show(ONLY_PURCHASING)`. What comes back, and with which access level?
2. **MERGE with NOT.** Now "everything except `purchasing.md`":
   ```python
   show({"operator": "NOT", "conditions": [ONLY_PURCHASING]})
   ```
   Which access levels do you see? What is in the terminal above the output?
3. **MERGE with OR.** "`purchasing.md` or `travel.md`":
   ```python
   show({"operator": "OR", "conditions": [ONLY_PURCHASING,
         {"field": "meta.source", "operator": "==", "value": "travel.md"}]})
   ```
   What do you expect after task 2? Afterwards, read in the documentation of Haystack when MERGE really combines two
   filters: `help(FilterPolicy)` or the docstring of `apply_filter_policy` in
   `haystack.document_stores.types.filter_policy`.
4. **A test that catches this.** Like the leak test in lesson 5.2, write a small script `filter_test.py` in the
   folder of the lesson: for the question about pay and each of the three filters above, it asks the MERGE retriever
   with `with_permissions(["everyone"], filter_)` and reports "tight" or "leak" per filter, with the blocked access
   levels. If something leaks, it ends as there with `raise SystemExit(...)`. That way an automatic run also notices
   that the test has failed. First check that without `with_permissions` it reports "leak" for NOT and OR, then that
   with `with_permissions` everything is tight:
   ```bash
   uv run python filter_test.py
   ```
5. Questions to think about:
   - Why does Haystack show only a warning here and not an error? Who sees this warning in production?
   - What happens with MERGE if someone sends a condition on `meta.access` themselves at call time? That is in the
     docstring too.
   - Why is a test better than a rule in the team ("always use MERGE")?

**Extra: which default moves the search?** In the video, the ranking of the version "Haystack defaults" was different
from ours. Four things set them apart, all in `with_haystack.py`:
- the embedder for the question does not normalize (`text_embedder(defaults=True)`);
- the dense search returns only 10 chunks (`top_k` is missing from the `QdrantEmbeddingRetriever` in the branch
  `if defaults:` of `build_search`);
- the keyword search is BM25L without stop words (`InMemoryBM25Retriever`, also only 10 chunks, in the same branch);
- `DocumentJoiner` puts both lists one after the other, so the ranker sees up to 20 chunks instead of our ten.

First measure the starting point, only part A of the measurement, without a model and without saving anything (for
us about half a minute):
```bash
uv run python measure.py search haystack_defaults --without-saving
```
Then set one of the four values to ours at a time, measure again and set it back:
- embedder: in `text_embedder` skip the line with `defaults`;
- dense search: add `top_k=len(chunks)` to the `QdrantEmbeddingRetriever`;
- keyword search: replace `InMemoryBM25Retriever(keyword_store)` with `OurBM25(chunks)`;
- joining: instead of the joiner `search.add_component("fusion", WeightedFusion([point_id(c) for c in chunks]))`, then
  connect `dense.documents` with `fusion.dense`, `keywords.documents` with `fusion.keywords` and `fusion.documents`
  with `ranker.documents`; the three lines with `joiner` go.

Which of the four moves Hit@1 and MRR the most? Would you have known that without measuring?

The model solution is in [solution.md](solution.md). Try it yourself first.
