# Exercise 4.12

The task runs in the lesson folder and needs bge-m3 and Qdrant, but no language model: about a minute.

## Task: Sentence filter with neighbouring sentence

In the video the sentence filter keeps from every chunk only the sentences that are similar enough to the question.
That saves many tokens, but sometimes the evidence sentence goes out with the rest: at the threshold 0.50 it is in
the context for only 51 instead of 56 questions. One idea: every sentence above the threshold brings its
neighbour before and after along.

1. Write a function `with_neighbours(keep)`. It gets `True` or `False` per sentence (above the threshold or not) and
   returns a list in which a sentence is also `True` if its neighbour before or after it is `True`. Watch the first
   and the last sentence.
2. Build a filter with it like `sentence_filter` in `after_retrieval.py`: the same parts from
   `parts_within_budget`, the same sentence vectors from `Run.sentence_vectors()`, the same threshold 0.50.
3. Count as `after_retrieval.py condense` does, for all 64 questions, how often the evidence sentence is still in
   the context (`gold_no`) and how many tokens remain on average (`U.tokens_of_text`). Put the row next to
   "budget 2,100", "budget 1,100" and "sentences ≥ 0.50".

Does the filter with neighbours lose the evidence less often? And where does it lie on tokens: closer to the sentence
filter or closer to the whole chunks?

Optional, with a language model: add your filter as a new condition to `after_retrieval.py` (list `SEARCH` and
`Run.chunks`). Copy `answers.jsonl` to `answers_qwen3-8b.jsonl` first. Then `after_retrieval.py generate` with
qwen3:8b generates only the 64 new answers. `judge.py judge` can judge them with
`ANSWERS=answers_qwen3-8b.jsonl`. A judge of your own judges all answers of the file anew; with a local model that
takes about an hour and a half. Beforehand `judge.py` checks whether the judge reads the longest message whole; with
Ollama it needs a larger window for that (see `.env.example`).

To measure, you add the name of your condition to `compare.py`: to the list `TABLES["sentences"]` and as a
comparison `("", "best first", "<your name>", "correct")` to `JUDGEMENTS["sentences"]`. Then
`compare.py sentences` and `compare.py judgements sentences` show your row, with
`ANSWERS=answers_qwen3-8b.jsonl JUDGEMENTS=judgements_<judge>.jsonl` in front of the command. Without these two
values `compare.py` stops, because the included file lacks your condition.

The solution is in `solution.md`, the code in `solution.py`.
