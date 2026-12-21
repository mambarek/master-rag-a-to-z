# Solution 4.6

## Task 1: The right weight for Qwen3

The solution is in [solution.py](solution.py). Qdrant must be running and the collection `handbook-qwen3-0.6b` from
the video must exist (`uv run python index.py --model qwen3-0.6b`). The script writes six runs
(`qwen3-weight-0.5` to `qwen3-weight-1.0`) into the log and compares each with dense only.

```
uv run python solution.py
```

My result (69 questions):

```
Weight   Hit@1    MRR  against dense only: better / worse  Verdict
0.5       0.86   0.89                           2 / 9      may be chance
0.6       0.87   0.91                           2 / 7      may be chance
0.7       0.87   0.91                           2 / 7      may be chance
0.8       0.90   0.93                           3 / 4      may be chance
0.9       0.93   0.95                           3 / 2      may be chance
1.0       0.90   0.93                           0 / 0      no difference
```

No weight helps Qwen3 measurably; every difference to dense only may be chance. The best value is 0.9, the same as
for bge-m3, but that is not a rule: with 0.5 BM25 pushes the correct section down for nine questions and up for only
two. Hit@1 moves between 0.86 and 0.93 depending on the weight, more than between the two models (0.90 against 0.91
dense only). So the weight of the hybrid search belongs to the model: whoever switches the model measures the weight
again. Here 0.9 happens to suit both models; with another model or other data it can be a different value.

## Task 2: Qwen3 behind an interface

```
ollama pull qwen3-embedding:0.6b
EMBED_MODEL=qwen3-embedding:0.6b uv run python api_model.py qwen3-ollama
EMBED_MODEL=qwen3-embedding:0.6b \
  EMBED_INSTRUCTION=$'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:' \
  uv run python api_model.py qwen3-ollama-instruction
uv run python compare.py qwen3 qwen3-ollama
uv run python compare.py qwen3 qwen3-ollama-instruction
```

My result:

| Run | Hit@1 | MRR | against `qwen3`: better / worse | Verdict (Hit@1) |
|---|---|---|---|---|
| `qwen3-ollama`, without instruction | 0.88 | 0.92 | 2 / 4 | may be chance |
| `qwen3-ollama-instruction` | 0.90 | 0.93 | 1 / 0 | no difference |

Without the instruction the correct section moves down for four questions and up for two; "F-31?" falls from rank 4
to rank 11. Hit@1 drops by only two points, and the bootstrap looks only at Hit@1, so the verdict is "may be
chance". The reason: the interface knows nothing about an instruction. `encode_query` from sentence-transformers puts
it in front of every question; with the server you have to do that yourself.

With the instruction the result is almost the same: 68 questions on the same rank, one ("Can I put WhatsApp on my
work laptop?") moves from rank 12 to rank 10. It cannot be exactly the same, because Ollama holds the model with
8 bits per parameter (Q8_0), sentence-transformers with 16 bits. That is the same idea as the quantization from part
6, this time for the parameters of the model instead of the vectors.

The lesson: the same model name does not mean the same result. Whoever uses a model by another route, locally or at
a provider, measures it again with the test set.
