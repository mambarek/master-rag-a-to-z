# Solution 6.2

Measured with qwen3:8b locally, bge-m3, Qdrant locally. The model's answers may be worded differently for you.

## 1. The error

After the change, `index.py` shows "1 new, 1 deleted, 46 unchanged". The running server, however, answers the
question only with `Internal Server Error`. Its terminal shows `500 Internal Server Error` and above it:

```
  File ".../hybrid.py", line 35, in dense
    scores[position[p.id]] = p.score  # a forbidden hit would be a KeyError here
KeyError: 'b3ae951e-eac8-51eb-9ed3-fa4fab8d95d4'
```

Why that is: at startup the server loaded the chunks and computed their IDs, plus the BM25 index. Qdrant now holds the
new chunk with £400, and the server does not know its ID. With the position IDs from 6.1 this would have gone wrong
silently: the changed chunk keeps its number, the server takes its old text for it, and the answer would still say
£300. An error is better than a wrong answer here.

## 2. The endpoint `/reload`

In `api.py`, after the other endpoints:

```python
@app.post("/reload")
def reload(role: str = Depends(role_from)) -> dict[str, int]:
    """After index.py: chunks, IDs and BM25 anew, the models stay loaded."""
    for r, allowed in ROLES.items():
        old = assistants[r].search
        assistants[r].search = Search(old.client, old.model, allowed)
    return {r: len(a.search.chunks) for r, a in assistants.items()}
```

`Search(...)` loads the chunks again, computes the IDs with `point_id` and rebuilds BM25, as at startup. We take the
client and the embedding model from the old search, so no model is loaded again.

My result:

```
{"everyone":42,"hr":46}
```

42 chunks for everyone, 46 for HR (plus the 4 from `hr.md`). Nobody searches the one chunk in quarantine.
`/reload` took about 5 ms, a restart of the server takes about 13 s. After that, without a restart:

```
Answer:   The allowance for a chair and a desk is £400 against a receipt [1].
Evidence: “For a chair and a desk there is a one-off allowance of £400 against a receipt.”
```

After `git checkout`, `check.py`, `index.py` and `/reload` the server answers with £300 again.

## 3. Who may reload?

With `role_from`, anyone who has any key may reload. For us that costs 5 ms. With a large handbook, however, the
server reads all chunks and rebuilds BM25, and whoever calls `/reload` in a loop slows down everyone else. Besides,
reloading is not a question to the handbook but maintenance. That is why it does not belong to a role.

Suggestion: a key of its own, `API_KEY_MAINTENANCE` in `.env`, created like the others, and a check of its own:

```python
def maintenance(key: str = Depends(key_header)):
    """Only whoever has the key for maintenance may reload, not a role."""
    expected = os.environ.get("API_KEY_MAINTENANCE", "")
    if not (expected and secrets.compare_digest(key, expected)):
        raise HTTPException(status_code=403, detail="Only with the key for maintenance")


@app.post("/reload", dependencies=[Depends(maintenance)])
def reload() -> dict[str, int]:
    ...  # as above
```

`dependencies=[...]` means: FastAPI calls `maintenance` before the endpoint, but needs no result from it. My result:
with `API_KEY_EVERYONE` 403 and "Only with the key for maintenance", with `API_KEY_MAINTENANCE` 200. The other way
round, the maintenance key belongs to no role: `/answer` and `/stream` reject it with 401. Whoever may maintain may
not read the pay bands with it.

## 4. Switching the model or the rule

The fingerprint sees only the payload. If you switch the embedding model, all IDs stay the same, and `index.py`
reports "0 new, 0 deleted, 47 unchanged". Qdrant then still holds the vectors of the old model, but the questions are
embedded with the new one. If the new model has vectors of another length, Qdrant rejects the search; if it has the
same length, it searches without an error, but badly. The same goes for `check.py`: the memory knows every text and
checks nothing with the new rule.

The fix: what determines the result belongs in the fingerprint, too. In `index.py`:

```python
MODEL = "BAAI/bge-m3"


def point_id(chunk):
    """The ID of a chunk: fingerprint of the model and the payload."""
    content = json.dumps(payload(chunk), ensure_ascii=False, sort_keys=True)
    return fingerprint(f"{MODEL}\n{content}")
```

and in `main` `SentenceTransformer(MODEL)`. `hybrid.py` takes `point_id` from `index.py`, so it computes along
automatically. Against today's collection that gives "47 new, 47 deleted" (checked with `compare`): switching the
model makes everything new once, after that it goes on incrementally.

In `check.py` accordingly for the memory:

```python
def memory_key(text):
    """Fingerprint for the memory: language model, rule and text."""
    return fingerprint(f"{os.environ['LLM_MODEL']}\n{RULE}\n{text}")
```

and in `main` `memory_key(c.text)` everywhere instead of `fingerprint(c.text)`. After a new rule the model then checks
all 47 chunks once. The old entries stay in `memory.json`; that does no harm, but you can also simply delete the
file.

Another way for the embedding model: put the model name into the name of the collection, for example
`handbook-bge-m3`. Then a new model gets a new collection, and the old one stays until you have switched over.
