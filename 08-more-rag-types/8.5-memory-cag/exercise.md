# Exercise 8.5

In the video both ways had their weakness: CAG reads the whole handbook and still sometimes says "not in the
handbook", the search does not find some things. A study from 2024 combines both: first the search, and only if the
model thinks the chunks it found are not enough, the whole knowledge in the prompt. You build the other order, first
CAG, then the search, and afterwards you work out both orders from the runs of the measurement.

Preparation:
1. Ollama is running with a context of 4,096 tokens as in the setup, Qdrant is running (`docker compose up -d`), the
   index from the lessons before is there.
2. For task 2 you need stored runs of `rag` and `cag` in the folder `measurements/`. If you have not run the
   measurement from the video yourself, one run each is enough:
   ```bash
   uv run python measure.py run cag
   uv run python measure.py run rag
   ```

Tasks:
1. In `cag.py`, write a function `cag_first(assistant, graph, question, sources)`. It answers the question with
   `answer`, that is with the whole handbook. If `NOT_THERE` comes back, it searches as in 7.4 with
   `find_in_graph(graph, question)` and lets `assistant.decide` answer with the chunks it found. It returns the text
   and the way: `"cag"` or `"search"`. Add a switch `--then-search` to `main`. For that the assistant needs the
   search, so `Assistant(args.role)`, and the graph from `build_graph(assistant)` in `graph.py`. Try three
   questions: "When are core hours?", "Is there a commuter benefit?" and a question where CAG said "not in the
   handbook" in your runs, but the search was right.
2. Work out both orders, without new runs. In `measure.py`, write a report `report_combined()`. Run by run you take
   one run of `rag` and one of `cag` (`zip`) and build two new runs from them:
   - **CAG first:** the row of CAG, unless its text is `NOT_THERE`. Then the row of RAG.
   - **RAG first:** the row of RAG, unless its text is `NOT_THERE`. Then the row of CAG.

   The seconds of a question are those of the first step, on a switch plus those of the second. Compare RAG, CAG and
   both orders with `share`, separately for questions with and without a source. Count how often the second step was
   needed, and print the mean seconds per question. For the difference between two ways you take `bootstrap` as in
   `compare`; `compare` itself puts a fixed "RAG" and "CAG" in front. Add the report to `main`.
3. Questions to think about:
   - For questions without a source, "not in the handbook" is right. What can the second step do there?
   - Which order is faster for you? And in the cloud, where every token in the prompt costs money, even from the
     cache a fraction of the price?
   - Do permissions and quarantine hold in both steps? Look at where the chunks come from in each.

Tip: `{e["id"]: e for e in run}` turns a run into a dictionary from the number of the question to its row. The row
with the number `"warm_up"` only exists with CAG. You give the finished runs to `per_case` as a list, the way
`read_runs` returns them.

The sample solution is in [solution.md](solution.md). Try it yourself first.
