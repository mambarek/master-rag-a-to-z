# Exercise 6.2

After the comparison, a running server does not know the changed chunk. So far only a restart helps, and that loads
the models again. It also works without.

Preparation:
1. Your `.env` from 6.1 with `API_KEY_EVERYONE` and `API_KEY_HR` (template in `.env.example`).
2. Run once, in the folder of this lesson: `uv run python check.py` and `uv run python index.py`.
3. Start the server, in a terminal of its own: `uv run uvicorn api:app --port 8080`. Wait for "Application startup
   complete". Ollama must be running.
4. For curl in the other terminal, load the two keys as shell variables (bash or zsh):
   `eval "$(grep '^API_KEY_' ../../.env)"`.

Tasks:
1. First see the error. Change the allowance and compare:
   `cp change/work.md ../../handbook/work.md`, then `uv run python check.py` and `uv run python index.py`. Ask the
   running server:
   ```
   curl localhost:8080/answer -H "X-API-Key: $API_KEY_EVERYONE" \
     --json '{"question": "How much is the allowance for a chair and a desk?"}'; echo
   ```
   What does it answer, and what is in its terminal?
2. Build an endpoint `POST /reload` in `api.py` that rebuilds the search for every role. The models should stay
   loaded. It should return how many chunks every role now searches. Restart the server once afterwards so that it
   knows the endpoint. Then:
   `curl -X POST localhost:8080/reload -H "X-API-Key: $API_KEY_EVERYONE"; echo` and
   `uv run python ask.py "How much is the allowance for a chair and a desk?"`.
   The answer must be £400, without another restart.
3. Bring the handbook back: `git checkout ../../handbook/work.md`, then `check.py`, `index.py`, `/reload` and ask
   once more. Now it must be £300 again.
4. Question to think about: who should be allowed to call `/reload`? Is the key for everyone enough?
5. Question to think about: you switch the embedding model or change `RULE` in `check.py`. What happens on the next
   run of `index.py` and `check.py`? How do you get that into the fingerprint?

Tip for 2: in `lifespan` you see how a search is created for every role. You need exactly that once more, with
`client` and `model` from the search that is already there.

The solution is in [solution.md](solution.md). Try it yourself first.
