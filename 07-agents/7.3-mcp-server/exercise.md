# Exercise 7.3

As in 7.1 and 7.2, our assistant can submit a leave request, but not withdraw one. This time you build the fourth
tool into the server, and the server asks the person itself.

Preparation:
1. Qdrant is running (`docker compose up -d` in the main folder of the repository), your `.env` from 6.1 is there,
   Ollama is running with qwen3:8b.
2. Run `uv sync` once in the main folder of the repository, so that the MCP package is installed.
3. Run once in the folder of this lesson: `uv run python check.py` and `uv run python index.py`.

Tasks:
1. In `server.py`, inside `build_server`, build a tool `withdraw_request(start: date)` with `@mcp.tool` and a
   description for the model in `description`. A request can be recognised by its first day, because two requests
   of the same person never overlap. Like `remaining_leave`, the tool knows who is signed in from `person`, fixed at
   the start of the server.
2. The same rules apply as in 7.1 and 7.2:
   - Only requests of the signed-in person.
   - Check first: is there a request that starts on this day? If not, an error goes to the model, without asking the
     person.
   - Then the question, for example "Withdraw the request for Alex Newman: 8 March 2027 to 10 March 2027 (3 working
     days)?"
   - Only after a yes remove the line from `leave_requests.jsonl`. Back to the model go the period and the new
     remaining leave.
   - Checking and removing are under the file lock, as with submitting.
3. The question comes through `Resolve` and `Elicit`, with a function of its own like `ask_about`.
4. Look at what the model reads after a no. Does `NO` fit withdrawing, too?
5. Try it out, in the folder of this lesson. Take a period that starts at least two weeks after today (in the video it
   was 8 to 10 March 2027):
   ```bash
   uv run python agent.py "Give me 8 to 10 March 2027 off."
   uv run python agent.py "Withdraw my leave from 8 March 2027."
   uv run python agent.py "How many days of leave do I have left?"
   ```
   Answer `y` both times. After that you have 18 days again. Then submit the request once more, withdraw it and this
   time answer `n`. Read carefully what the model makes of it.
6. Extra: offer the table of contents of the handbook as a resource, that is the chapters with their sections. Then
   start ollmcp as in part 4 and fetch the resource there. Think first: which chapters may it show?
7. Something to think about: why do you not have to touch `agent.py` for the new tool?

Hint for checking: you need a small function `find_request(person, start, requests)` in `tools.py` twice: in the
tool and in the function for the question. If you did the exercise from 7.2, you can take it from there.

Hint for the question: the end of the request is not in the call but in the file. With one more argument,
`confirmation` can also ask about withdrawing. And if there is nothing to ask, your function returns a
`Confirmation` straight away instead of `Elicit`, like `ask_about`.

Hint for the resource: you register a resource with `@mcp.resource`. First it gets an address, for example
`handbook://contents`. `outline` from `document.py` gives you the chapter and sections of a file. Who may read a
file is in its header, you know that from 5.2. In ollmcp, `/res` shows the resources, and it also says there how to
fetch one.

The sample solution is in [solution.md](solution.md). Try it yourself first.
