# Sample solution 2.4

Code: [solution.py](solution.py). Run it in this folder:

```bash
uv run python solution.py
```

The function returns pairs of number and source, so that the numbers match the answer.
To build it into `rag.py`: store the answer in a variable `reply` and replace the source loop with
`for n, (score, s) in cited(reply, hits):`, without `enumerate`.
