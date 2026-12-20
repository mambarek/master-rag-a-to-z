# Exercise 3.4 (optional, needs the packages from part 2)

Each of the two Faithfulness prompts comes with one example: an answer about Albert Einstein to split into
statements, and a text about a student called John to check statements against. Our answers are about a company
handbook, and some of them say "That is not in the handbook." Does the judge do better with examples from our own
domain?

A ragas prompt keeps its examples in the list `examples`, as pairs of input and output. You can replace them:

```python
from ragas.metrics.collections.faithfulness.util import (
    StatementGeneratorInput, StatementGeneratorOutput)

metric.statement_generator_prompt.examples = [
    (StatementGeneratorInput(question="...", answer="..."),
     StatementGeneratorOutput(statements=["...", "..."])),
]
```

The instruction stays as it is; only the examples change.

1. Create a Faithfulness metric as in `with_ragas.py` and look at the examples of its two prompts:
   `statement_generator_prompt` (split) and `nli_statement_prompt` (check). The input and output classes are in the
   same module, `ragas.metrics.collections.faithfulness.util`.
2. Write your own examples in the style of the handbook: an answer to split, and a context with statements, some
   supported and some not. Invent the rules. Do not take them from the handbook or the test set, otherwise the
   examples give answers away. Decide how the judge should treat "That is not in the handbook." and add an example
   for it.
3. Measure Faithfulness with your examples for all 74 answers, without citation numbers as in `with_ragas.py`. This
   takes about six minutes.
4. Compare case by case with `example/ragas.jsonl`: How many cases are higher, how many lower? The function `changed`
   from `side_by_side.py` helps you. Read two cases that changed yourself
   (`uv run python ../3.3-answers/show.py ../3.3-answers/example/judgements.jsonl no.`): Which verdict is right?

Would you keep your examples? What do you base that on?

The solution is in [solution.md](solution.md). Try it yourself first.
