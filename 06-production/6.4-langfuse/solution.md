# Solution 6.4

Measured with qwen3:8b locally, Qdrant locally, Langfuse 4.88.0 and the package langfuse 5.3.0.

## 1. The endpoint `/feedback`

In `api.py`, the Langfuse client joins the imports:

```python
from langfuse import Langfuse
```

Before `stream`, the model for the body and the endpoint:

```python
class Feedback(BaseModel):
    trace_id: str
    good: bool


@app.post("/feedback")
def feedback(judgement: Feedback, role: str = Depends(role_from)):
    """Thumbs up or down: the judgement as a score on the trace in Langfuse."""
    client = LangfuseTrace.client or Langfuse(base_url=os.environ["LANGFUSE_BASE_URL"])
    client.create_score(trace_id=judgement.trace_id, name="feedback",
                        value=1 if judgement.good else 0, data_type="BOOLEAN")
    return {"trace_id": judgement.trace_id, "good": judgement.good}
```

We do not use `role` any further. But through `Depends(role_from)` only someone with a valid key may send feedback;
a wrong key gets 401, as with `/answer`.

## 2. Trying it out

```bash
curl -i localhost:8080/answer -H "X-API-Key: $API_KEY_EVERYONE" --json '{"question": "Can I put WhatsApp on my work laptop?"}'; echo
```

The header contains, for example, `x-trace-id: edfb8f2e2ab5401883a5c76d9aaec609`. Then:

```bash
curl localhost:8080/feedback -H "X-API-Key: $API_KEY_EVERYONE" --json '{"trace_id": "edfb8f2e2ab5401883a5c76d9aaec609", "good": false}'; echo
```

Answer: `{"trace_id":"edfb8f2e2ab5401883a5c76d9aaec609","good":false}`. In Langfuse the score `feedback` with the
value False then hangs on exactly this trace; you see it when you open the trace.

## 3. Feedback right after a restart

`LangfuseTrace.client` is only created by the first trace. If a feedback comes first after a restart, it is still
`None`. That is why the solution says `LangfuseTrace.client or Langfuse(…)`: if the client is missing, we create one,
with the same explicit address. Tried out: after the restart the feedback on an older trace came first, and
afterwards the score `feedback` with the value True hung on that trace in Langfuse. With only
`LangfuseTrace.client.create_score(…)` there is an `AttributeError` at this point, and the answer is 500.

One more thing I noticed: the client sends the score in the background. When I stopped the server within a second of
the feedback, the score never arrived. With the server running, it was there a few seconds later.

## 4. Why is the trace ID enough?

The ID is the same everywhere: in the header of the answer, in `traces.jsonl` and in Langfuse. So the server does not
have to remember anything about the request to assign the judgement later. That is the gain from 6.3: one ID per
request connects everything that comes later for that request, whether a report, feedback or a rating.

There is one limit: the server does not check whether the ID belongs to a real request, or whether the caller asked
it. In a real app you would therefore only accept feedback for your own requests.
