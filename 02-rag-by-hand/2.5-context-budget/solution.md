# Sample solution 2.5

Code: [solution.py](solution.py). Run it in this folder, with Ollama running:

```bash
uv run solution.py
```

Result at the recording (qwen3:8b, handbook without `purchasing.md`, 42 chunks):

| Reserve | Method | Chunks | Prompt | Free up to the limit |
|---|---|---|---|---|
| 2,500 | `fill` | 30 | 1,582 | 14 |
| 2,500 | `fill_gaps` | 30 | 1,582 | 14 |
| 3,000 | `fill` | 19 | 1,059 | 37 |
| 3,000 | `fill_gaps` | 20 | 1,091 | 5 |

Why so little? Our chunks are all similarly small, about 30 to 75 tokens with the source
line. If one no longer fits, the next one usually does not fit either. With 3,000,
`fill_gaps` still finds a short chunk ("Visitors") that fits into the gap.

Skipping helps more when the chunks differ a lot in size, for example whole sections or
whole files. But keep in mind: whatever moves up fits the question worse than everything
before it. More text is not automatically better. That is why `budget.py` stays with the
simpler `fill`.
