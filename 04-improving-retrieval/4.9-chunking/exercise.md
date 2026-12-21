# Exercise 4.9

All tasks run in the lesson folder, against the Qdrant from 4.1 (`docker compose up -d` in the main folder of the
repository). The measurement creates the collection `law_chunks` itself. You add new variants to `VARIANTS` in
`measure.py` (name → function that splits a text) and measure them with `Measurement().measure(name)`. The output
comes from `table()` and `verdict_line()`.

## Task 1: Fixed size 384

In the video we measured 256 and 512 tokens, each with 0, 10 and 20% overlap.

1. Measure fixed size 384 with 0, 10 and 20% overlap.
2. Look at "cut" (evidence sentences cut in two), MRR and the budget of 2,100 tokens. Does 384 lie between 256 and
   512, or does it stand out?

## Task 2: Recursive without the sentence level

Our `recursive()` splits at paragraphs first, then at lines, then at sentences, and last at words. The default list
of LangChain knows no sentences: paragraphs, lines, words.

1. Measure recursive 256 and 128, each with and without the sentence level
   (`separators=("\n\n", "\n", " ")`).
2. How many evidence sentences get cut without the sentence level?
3. With `n_tokens()` and `sentences()` from `chunking.py`, count the lines of our laws that are longer than 128
   tokens, and the lines that hold more than one sentence. When does the sentence level act at all, and why does it
   act so rarely in British legislation?

## Task 3: The percentile in semantic chunking

Semantic chunking cuts where the distance between two neighbouring sentences is larger than the percentile.

1. Measure percentiles 80, 90 and 95.
2. Compare the number of chunks, the average tokens, MRR and the budget of 2,100. What do you gain with fewer cuts,
   and what do you lose?

## Task 4: Which part of the header line works?

The header line in structure chunking has three parts: the law, the part of the law, and the provision with its
title.

1. Write a variant that puts only the provision ("Regulation 12 Rest breaks") in front of the text, without the law
   and the part.
2. Measure it between structure without a header line and structure with the whole header line. Which part makes
   the difference? How sure is the verdict?

The solution is in `solution.md`, the code in `solution.py`.
