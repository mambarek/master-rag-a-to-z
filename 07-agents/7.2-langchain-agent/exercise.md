# Exercise 7.2

As in 7.1, our agent can submit a leave request, but not withdraw one. This time you build the fourth tool with
LangChain, and the middleware asks the person.

Preparation:
1. Qdrant is running (`docker compose up -d` in the main folder of the repository), your `.env` from 6.1 is there,
   Ollama is running with qwen3:8b.
2. Run `uv sync` once in the main folder of the repository, so that LangChain is installed.
3. Run once in the folder of this lesson: `uv run python check.py` and `uv run python index.py`.

Tasks:
1. Build a tool `withdraw_request(start: date)` in `tools.py` with `@tool`. A request can be recognised by its first
   day, because two requests of the same person never overlap. It needs:
   - a description for the model in `description`,
   - the argument `runtime: ToolRuntime[Context]`, so that the tool knows the signed-in person,
   - an entry in `TOOLS`.
2. The same rules apply as in 7.1:
   - Only requests of the signed-in person.
   - Check first: is there a request that starts on this day? If not, an error goes to the model, without asking the
     person.
   - Then the question to the person, for example "Withdraw the request for Alex Newman: 8 March 2027 to 10 March
     2027 (3 working days)? (y/n)".
   - Only after a yes remove the line from `leave_requests.jsonl`. Back to the model go the period and the new
     remaining leave.
3. The middleware asks the person. Give `interrupt_on` in `agent.py` a second entry for `withdraw_request`, with a
   function of its own for `when` and one of its own for `description`.
4. Look at what the model reads after a no in `ask_agent`. Does `DECLINED` fit withdrawing, too?
5. Try it out, in the folder of this lesson. Take a period that starts at least two weeks after today (in the video it
   was 8 to 10 March 2027):
   ```bash
   uv run python agent.py "Give me 8 to 10 March 2027 off."
   uv run python agent.py "Withdraw my leave from 8 March 2027."
   uv run python agent.py "How many days of leave do I have left?"
   ```
   If you joined in with the video, the request is already in `leave_requests.jsonl`. Then start with the second
   command. Answer `y`. After that you have 18 days again. Then submit the request once more, withdraw it and this
   time answer `n`. Read carefully what the model makes of it.
6. Something to think about: `when` has already checked whether the request exists. Why does your tool check once
   more?

Hint for checking: you need a small function `find_request(person, start, requests)` in `tools.py` three times: in
the tool, for `when` and for the text of the question. You know `requests_of` and `next(…, None)` from 7.1.

Hint for the date: for `when` and `description`, `start` still arrives as text. How to check it with the schema of
the tool is shown by `period`.

Hint for the question: the end of the request is not in the call but in the file. And with one more argument,
`confirmation` can also ask about withdrawing.

The sample solution is in [solution.md](solution.md). Try it yourself first.
