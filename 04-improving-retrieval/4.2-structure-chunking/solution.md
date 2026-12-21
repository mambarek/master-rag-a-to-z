# Solution 4.2

Code: [solution.py](solution.py). Qdrant has to be running (`docker compose up -d` in the course folder). Run it in
this folder:

```bash
uv run python solution.py
```

Result with bge-m3 and Qdrant 1.20.3 (measured on 21 December 2026):

| Variant | Chunks | Avg chars | Hit@3 | MRR | everyday |
|---|---|---|---|---|---|
| structure 100 | 115 | 72 | 0.97 | 0.95 | 0.89 |
| structure 150 | 83 | 113 | 0.96 | 0.94 | 0.89 |
| structure 200 | 56 | 159 | 0.94 | 0.94 | 0.83 |
| structure 300 | 47 | 177 | 0.96 | 0.94 | 0.89 |
| structure 500 | 45 | 183 | 0.96 | 0.94 | 0.89 |
| structure, whole sections | 45 | 183 | 0.96 | 0.94 | 0.89 |

The smallest limit finds best: with 100 characters almost every chunk is a single sentence, and Hit@3 rises to
0.97. From 300 characters on nothing changes any more, because almost all sections of the handbook are shorter.
In between, 200 is a little worse than 300: one everyday question drops out of the first three.

But: a single sentence is often too little context for the answer. With three chunks the model gets only three
sentences. And with such small differences (69 questions, one question is 0.01 to 0.02) a lot of chance is
involved. We will see the way out later: search small, but give the model the whole section.
