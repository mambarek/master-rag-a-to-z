# Exercise 7.1

Our agent can submit a leave request, but it cannot withdraw one. Whoever changes their plans is stuck with it.
Build a fourth tool for that.

Preparation:
1. Qdrant is running (`docker compose up -d` in the main folder of the repository), your `.env` from 6.1 is there,
   Ollama is running with qwen3:8b.
2. Run once in the folder of this lesson: `uv run python check.py` and `uv run python index.py`.

Tasks:
1. Build a tool `withdraw_request(start)` in `tools.py`. A request can be recognised by its first day, because two
   requests of the same person never overlap. It needs:
   - a Pydantic model for the argument `start`,
   - an entry in `TOOLS` with a description for the model,
   - an entry in the dictionary of `call`,
   - a method in the `Toolbox`.
2. The same rules apply as for requesting:
   - Only requests of the signed-in person.
   - Check first: is there a request that starts on this day? If not, an error goes to the model, without asking the
     person.
   - Then the question to the person, for example "Withdraw the request from 1 March 2027 to 3 March 2027? (y/n)".
   - Only after a yes remove the line from `leave_requests.jsonl`. Back to the model go the period and the new
     remaining leave.
3. Try it out, in the folder of this lesson. Take a period that starts at least two weeks after today (in the video it
   was 1 to 3 March 2027; write the year, without one the model may take the current year):
   ```bash
   uv run python agent.py "Give me 1 to 3 March 2027 off."
   uv run python agent.py "Withdraw my leave from 1 March 2027."
   uv run python agent.py "How many days of leave do I have left?"
   ```
   Answer `y` twice. After that you have 18 days again. Then submit the request once more, withdraw it and this time
   answer `n`. Read carefully what the model makes of it.
4. Something to think about: why is it not enough to write "only your own requests" into the description of the
   tool?

Hint for checking: `requests_of` already gives you all requests of the person. You find the first matching one with
`next(…, None)`.

Hint for removing: read all lines, keep the others and write the file anew with `write_text`.

The sample solution is in [solution.md](solution.md). Try it yourself first.
