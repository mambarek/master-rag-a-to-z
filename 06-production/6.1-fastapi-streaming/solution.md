# Solution 6.1

## 1. The same question, two keys

```
uv run python ask.py "When can I move up to a higher pay band?"
uv run python ask.py "When can I move up to a higher pay band?" --key API_KEY_HR
```

My result (qwen3:8b locally, temperature 0, twice the same):

```
Sources after 0.3 s:
[1] Working Time and Place of Work › Overtime
[2] Learning and Development › Mentoring
[3] Learning and Development › Annual Review
Answer:   That is not in the handbook.
first word after 0.8 s, finished after 0.8 s
```

```
Sources after 0.2 s:
[1] Personnel: HR Only › Pay Bands
[2] Working Time and Place of Work › Overtime
[3] Learning and Development › Annual Review
Answer:   You can move up to a higher pay band once a year, on 1 April [1].
Evidence: “Moving up to a higher band is possible once a year, on 1 April.”
first word after 1.2 s, finished after 1.7 s
```

The times in the last line vary a little from run to run.

Why that is: in `role_from` the server looks up which role the key belongs to. With `API_KEY_EVERYONE` it searches
only the chunks of the role "everyone". The chapter "Personnel" does not appear in the search at all, so it is missing
from the sources, and the assistant honestly says that it is not in the handbook. With `API_KEY_HR` the chapter is
included, as in 5.2 with `--role hr`. The difference: the role is no longer chosen by whoever asks. Whoever only has
the key for everyone cannot get at the pay bands.

## 2. The page `/docs`

At `http://localhost:8080/docs` FastAPI shows both endpoints, `/answer` and `/stream`, with the fields from `Request`
and `Result`. At the top right there is "Authorize", because `api.py` reads the key with `APIKeyHeader`. There you
enter the value of `API_KEY_EVERYONE`; after that the page sends it with every request in the header `X-API-Key`.

Without a key the server answers with 401 and `{"detail": "Not authenticated"}`. FastAPI writes this text itself; our
function `role_from` does not even run. With a wrong key our text comes: 401 and `{"detail": "Unknown key"}`.

The page loads its scripts from the internet. Without a connection it stays empty; the API itself still works.

## 3. Fields in another order

`stream_answer` checks exactly once, namely at the moment the field `answer` appears for the first time. If the model
writes `answer` first, `from_json` returns at this point, for example, `{"answer": ""}`: there is no `in_handbook` and
no evidence yet. `part.get("in_handbook")` is `None`, `supported([], sources)` is `False`, so `break` ends the loop.
The user gets "That is not in the handbook." and not a word of the unchecked answer.

I replayed this without a model, with a made-up output that comes in character by character:

| Order of the fields | What `/stream` sends |
|---|---|
| evidence, in_handbook, answer (as in the schema) | the answer piece by piece, at the end the evidence |
| answer, evidence, in_handbook | "That is not in the handbook." |
| evidence, answer, in_handbook | "That is not in the handbook." |

So the code is safe because, when in doubt, it declines, as in 5.1. But it costs something: a correct answer would be
declined just because the fields are in another order. That is why it matters that the model keeps to the order in
the schema. Ours does: with `/stream` and `/answer` the answers were the same, 20 of 20, and over the whole test set
86 of 86. If you switch the model or the server, run `measure.py` again.
