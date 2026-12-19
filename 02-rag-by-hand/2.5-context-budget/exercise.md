# Exercise 2.5

`fill` stops at the first chunk that no longer fits into the budget. But a shorter chunk
further down the list might still fit. Write
`fill_gaps(tokenizer, rules, question, hits, limit, overhead)`: it skips a chunk that
does not fit and carries on with the next one. The chosen chunks stay in the order of the
search, and like `fill` it returns the chosen and the left-out chunks.

Then compare both with the long question from `too-long`, once with a reserve of 2,500
and once with 3,000 tokens: How many chunks does each one take, and how many tokens
remain free up to the limit? Think about why the difference is so small, and when
skipping would help more.

The sample solution is in [solution.md](solution.md). Try it yourself first.
