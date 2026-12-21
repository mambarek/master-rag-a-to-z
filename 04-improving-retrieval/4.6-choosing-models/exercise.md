# Exercise 4.6

## Task 1: The right weight for Qwen3

We chose the weight 0.9 for the hybrid search in 4.3, for bge-m3. Does Qwen3 need a different weight?

1. Run Qwen3 (`--model qwen3-0.6b`) with the weights 0.5, 0.6, 0.7, 0.8 and 0.9, each under its own name. You
   already have the dense-only run (`qwen3`, weight 1.0) from the video.
2. Compare every run against `qwen3` with `compare.py`. Does BM25 help at any weight?
3. What does this mean when you switch models?

Tip: `uv run python experiment.py qwen3-weight-0.6 --model qwen3-0.6b --weight 0.6` creates one run.

## Task 2: Qwen3 behind an interface

Ollama offers Qwen3-Embedding as well. Measure it with `api_model.py` and compare it with the run `qwen3` from the
video, where sentence-transformers loaded the model itself.

1. Get the model: `ollama pull qwen3-embedding:0.6b` (a little over 0.6 GB).
2. Start `api_model.py` with `EMBED_MODEL=qwen3-embedding:0.6b` and a name of your own for the run.
3. Compare with `qwen3`. What is missing? Think of `encode_query` from part 2.
4. Put the instruction in front yourself with `EMBED_INSTRUCTION` and measure again. How close do you get to
   `qwen3`?

Tip: The instruction of Qwen3 is
`Instruct: Given a web search query, retrieve relevant passages that answer the query`, followed on a new line by
`Query:`. In zsh and bash you write the line break as `$'...\n...'`.

The solution is in [solution.md](solution.md). Try it yourself first.
