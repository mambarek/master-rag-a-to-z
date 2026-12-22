# Exercise 9.1

In the video we changed about ten defaults in LlamaIndex until it was set up like our assistant, and then it searched
the same way. But which of these values costs the most if you forget it? You put back one value at a time, measure
only the search, and look once in the recorder at what another default sends to the model. Guess first, and write
your guess down.

Preparation:
1. The extra `frameworks` is installed (`uv sync --extra frameworks`, see the README), Ollama and Qdrant are running,
   the collection of LlamaIndex is there:
   ```bash
   uv run python with_llamaindex.py index
   ```
2. Measure the starting point once. `search` measures only part A of the measurement, without the model and without
   saving anything; on my computer it takes about 20 seconds:
   ```bash
   uv run python measure.py search llamaindex
   ```
   Write down Hit@1, Hit@3 and MRR.

Tasks:
1. **top-k of the fusion.** In `LlamaIndexAssistant.__init__`, delete the line `similarity_top_k=CANDIDATES` in the
   `QueryFusionRetriever` and measure again. How many chunks does the reranker get now? What does that mean for the
   three chunks in the prompt? Put the line back afterwards.
2. **Mixing without rescaling.** Set `mode="simple"` instead of `"relative_score"` and measure. `simple` takes the
   highest score of each chunk from both lists, without bringing them to 0 to 1 first. Before that, look at the range
   the scores of the two lists are in. In the folder of the lesson with `uv run python`:
   ```python
   from with_llamaindex import LlamaIndexAssistant
   a = LlamaIndexAssistant()
   dense, keywords = a.search._retrievers  # the underscore means: actually internal
   question = "How many days of annual leave do I get?"
   print([round(n.score, 2) for n in dense.retrieve(question)[:5]])
   print([round(n.score, 2) for n in keywords.retrieve(question)[:5]])
   ```
   What do you expect from `simple`? Put `relative_score` back afterwards.
3. **Metadata in the text.** In `node`, delete the four lines with `excluded_…`, `metadata_template` and
   `text_template`. Print `node(c).get_content(metadata_mode=MetadataMode.EMBED)` for one chunk
   (`from llama_index.core.schema import MetadataMode`): what stands in front of the text now? Index again (`index`,
   about ten seconds on my computer) and measure. Put everything back afterwards and index once more.
4. **Extra calls.** Set `num_queries=4` in the fusion and ask a question:
   ```bash
   uv run python with_llamaindex.py ask "How many days of annual leave do I get?"
   ```
   How many requests does the recorder show? In `main`, below the line that prints `line(entry)`, add a line
   `print(entry["body"]["messages"])`: what does LlamaIndex ask the model for in the first request, and what does it
   tell the model about our handbook? Put `num_queries=1` back and delete the line.
5. Questions to think about:
   - Which of the three values from tasks 1 to 3 costs the most? Would you have known without measuring?
   - Task 4 makes every question more expensive. When could it still be worth it? (Keyword: multi-query.)
   - Which of these defaults do you notice in the answer, and which only in the measurement?

Tip: The guard `check_collection` only counts the chunks, not their text. After task 3, LlamaIndex therefore searches
the newly embedded chunks without an error message; don't forget the second `index` at the end.

The sample solution is in [solution.md](solution.md). Try it yourself first.
