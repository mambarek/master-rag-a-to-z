# Exercise 6.1

Our web API determines the role from the key and streams only checked answers. Try both yourself.

Preparation:
1. Put two keys of your own into your `.env`, `API_KEY_EVERYONE` and `API_KEY_HR` (template in `.env.example`). You
   create a key with `uv run python -c "import secrets; print(secrets.token_urlsafe(24))"`.
2. Run once, if not done yet: `uv run python check.py` and `uv run python index.py`.
3. Start the server, in a terminal of its own: `uv run uvicorn api:app --port 8080`. Wait for "Application startup
   complete". Ollama must be running.
4. For curl in the other terminal, load the two keys as shell variables (bash or zsh, in the folder of this lesson):
   `eval "$(grep '^API_KEY_' ../../.env)"`. That reads only the two lines with `API_KEY_`.

Tasks:
1. Ask `ask.py` about the pay band, once with the default key and once with the key of HR:
   `uv run python ask.py "When can I move up to a higher pay band?"` and the same with `--key API_KEY_HR`. The same
   question, a different answer: why is that? Look at the sources, too.
2. Open `http://localhost:8080/docs` in the browser. FastAPI builds a page from the Pydantic models where you can try
   things out. Enter a key via "Authorize" and ask a question at `/answer`. What happens without a key?
3. Question to think about: what happens in `/stream` if the model writes the field `answer` before the evidence? Why
   is the code still safe? And what does it cost?

Tip for 3: read `stream_answer` in `api.py` line by line and think about what `from_json` returns when
`{"answer": "30 days` arrives first.

The solution is in [solution.md](solution.md). Try it yourself first.
