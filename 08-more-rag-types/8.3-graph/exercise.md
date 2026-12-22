# Exercise 8.3

Questions about a whole kind of thing are hard for the graph. One example is "Which forms are there in the
handbook?". The local search takes the two entities that are most similar to the question. That is at most two
forms, but the handbook has five. Yet our graph knows the kind of every entity. In part 3 you fetched all nodes of the
kind "Form" with one line. Now you build a route of your own from that.

Preparation:
1. Ollama is running with qwen3:8b, your `.env` from 6.1 is there.
2. Run this once in the folder of this lesson: `uv run python check.py`. The extraction from the video is in the
   repository as `knowledge_graph.jsonl`. That saves you the six minutes for `extract`.
3. Look at what the local search delivers today:
   ```bash
   uv run python knowledge_graph.py ask "Which forms are there in the handbook?" --route local
   uv run python knowledge_graph.py ask "Which forms are there in the handbook?" --route vector10
   ```

Tasks:
1. In `knowledge_graph.py`, write a function `kind_in_question(question)`. It returns the kind from `KINDS` that the
   question names, in the singular or plural. If the question names no kind, it returns `None`. You get the kinds as
   a tuple with `typing.get_args(KINDS)`. Make sure that "information" does not count as "Form" and "personal" not
   as "Person".
2. Write `by_kind(knowledge_graph, question, ids)`. It returns the sections of all nodes of this kind, in the order of
   `ids`, that is as in the corpus. If the question names no kind, it returns an empty list.
3. Turn it into a route: in `Routes.sections`, `route == "kind"` returns the sections from `by_kind`, without edge
   lines. And `"kind"` goes at the end of `ROUTES`. Then try it:
   ```bash
   uv run python knowledge_graph.py ask "Which forms are there in the handbook?" --route kind
   ```
   How many sections does the model get? How many of the five forms does the answer name, and is it right about
   what each one is for? You can count them in the handbook like this:
   `grep -oh "F-[0-9]*" ../../handbook/*.md | sort -u`. The `-h` leaves out the file names; otherwise F-17 would be
   there twice.
4. Try two more questions: "Which deadlines do I need to know?" and "Which amounts does the handbook mention?".
   Compare each with `--route vector10`.
5. Questions to think about:
   - The kinds were assigned by an 8B model. In part 2 you saw that it makes mistakes doing so. What happens to your
     route if a deadline is in the graph as a "Rule"?
   - Some kinds have a great many sections. Does that still fit into the context of 4,096 tokens? What would you do if
     not?
   - When should the assistant take this route, and when the vector search? Remember the router from 8.2.

Hint on the plural: most kinds just add an "s", like "forms" and "rules"; "processes" adds "es". Only "Person" changes
completely: "people". A small dictionary for this one is enough.

The sample solution is in [solution.md](solution.md). Try it yourself first.
