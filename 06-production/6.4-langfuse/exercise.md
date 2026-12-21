# Exercise 6.4

Since 6.3 the server sends the trace ID back with every answer, in the header `X-Trace-Id`. With it, an app can later
report whether the answer helped: thumbs up or thumbs down. In Langfuse such a judgement is called a score, and it
is attached directly to the trace.

Preparation:
1. Langfuse is running, as in the video: `uv sync --extra langfuse`, in the folder of this lesson
   `uv run python set_up.py` and `docker compose up -d`.
2. Your `.env` from 6.1 with the three values for Langfuse (`set_up.py` adds them). Ollama must be running.
3. Run once: `uv run python check.py` and `uv run python index.py`.

Tasks:
1. Build an endpoint `POST /feedback` in `api.py`. In the body it gets a trace ID `trace_id` (text) and a judgement
   `good` (true or false), and it requires the same key as `/answer`. It sends the judgement to Langfuse as the score
   `feedback`:
   `create_score(trace_id=…, name="feedback", value=…, data_type="BOOLEAN")`, with 1 for good and 0 for bad.
2. Try it out: ask a question with `curl -i`, take the ID from the header and send it to `/feedback`. Then look at
   the trace in Langfuse.
3. Restart the server and send a feedback first, before any question, for example for the ID from task 2. Does that
   work, too?
4. Something to think about: why is the trace ID from the header enough for the judgement to end up at the right
   trace?

Hint for 1: `LangfuseTrace` has the client in the class attribute `client`. You build a model for the body with
`BaseModel`, like `Request`.

Hint for 3: when is `LangfuseTrace.client` created?

The sample solution is in [solution.md](solution.md). Try it yourself first.
