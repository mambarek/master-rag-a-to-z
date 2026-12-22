# Solution 7.3

Measured with qwen3:8b locally via Ollama, Qdrant locally. The agent asks with temperature 0, each of its flows came
out the same in every repetition. With ollmcp the wording varies, more on that in section 3.

## 1. The helpers in `tools.py`

`confirmation` gets one more argument. That way the same function also asks about withdrawing:

```python
def confirmation(name, start, end, action="Submit"):
    """The question to the person, with the name. action is "Submit" or "Withdraw"."""
    days = working_days(start, end)
    unit = "working day" if days == 1 else "working days"
    span = f"{written(start)} to {written(end)} ({days} {unit})"
    return f"{action} the request for {name}: {span}?"
```

Below it the search for the request. You need it twice: for the question and in the tool.

```python
def find_request(person, start, requests=REQUESTS):
    """The request of a person that starts on this day. None if there is none."""
    return next((request for request in requests_of(person, requests)
                 if request["start"] == start.isoformat()), None)
```

If you did the exercise from 7.2, both are already there. They depend neither on LangChain nor on MCP.

## 2. The tool in the server

In `server.py` the import, with `find_request` and `written` added:

```python
from tools import (PORTAL, REQUESTS, account, as_text, check_request, confirmation,
                   find_request, name_of, search_with, working_days, written)
```

Below `NO` the text for a no when withdrawing:

```python
STAYS = "The person decided to keep the request. It stays in place."  # when withdrawing
```

After `submit` its counterpart, also outside `build_server`:

```python
def withdraw(person, request, portal=PORTAL, requests=REQUESTS):
    """Removes exactly the line of this request. Back go the period and the new remaining."""
    lines = requests.read_text(encoding="utf-8").splitlines()
    keep = [line + "\n" for line in lines if json.loads(line) != request]
    requests.write_text("".join(keep), encoding="utf-8")
    withdrawn = {"start": request["start"], "end": request["end"]}
    return {"withdrawn": withdrawn, "remaining": account(person, portal, requests)["remaining"]}
```

In `build_server`, after `request_leave`, the question and the tool:

```python
    def ask_before_withdrawing(start: date) -> Confirmation | Elicit[Confirmation]:
        """The question for withdrawing. It only asks about a real request."""
        request = find_request(person, start, requests)
        if request is None:
            return Confirmation(yes=False)  # no question, the tool reports the error
        end = date.fromisoformat(request["end"])  # the end is in the file
        question = confirmation(name_of(person, portal), start, end, "Withdraw")
        return Elicit(question, Confirmation)

    @mcp.tool(description="Withdraws a leave request of the signed-in person, recognized by "
                          "its first day. The person is asked beforehand.")
    def withdraw_request(
        start: date,
        answer: Annotated[ElicitationResult[Confirmation], Resolve(ask_before_withdrawing)],
    ) -> str:
        with FileLock(f"{requests}.lock"):  # as with submitting: check and write
            request = find_request(person, start, requests)
            if request is None:  # here, too, the tool checks itself
                return as_text({"error": f"No request from {written(start)}."})
            match answer:
                case AcceptedElicitation(data=Confirmation(yes=True)):
                    return as_text(withdraw(person, request, portal, requests))
                case _:
                    return as_text({"not_withdrawn": STAYS})
```

What is in it:
- `withdraw` stands outside `build_server`, like `submit`. It is pure work on the file, without MCP, and can be
  tested on its own.
- When removing, we compare whole dictionaries: exactly the line of this request goes, the others stay.
- `find_request` only searches among the requests of the signed-in person, because `requests_of` filters by them. The
  person comes from `build_server`, that is from the start of the server, not from the model.
- `@mcp.tool` builds the schema from the function. `answer` is filled by `Resolve`, so the schema only contains
  `start`, as a date. The model sees no more.
- `ask_before_withdrawing` is for withdrawing what `ask_about` is for requesting: if there is no request, the server
  asks nobody, and the tool reports the error.
- The call only contains the first day. `ask_before_withdrawing` gets the end from the file. So the question shows
  what would really be removed.
- The question runs before the tool takes the lock. That is why the tool searches for the request once more under the
  lock. If a second program has removed it in the meantime, it reports "No request from 8 March 2027." and removes
  nothing, even after a yes.
- After a no the model reads `STAYS` with its own key, not `NO`. Why, see section 4.

I also checked the solution with 11 cases, client and server in the same process, the search played: with yes, with
no, with cancel and with `yes: false`, without a matching request, without a file, with the request of another
person, with several lines in the file, with a wrong date, and with a request that disappears between the question
and the answer (after yes and after no). Every case came out as described above. On top of that the list of tools
(now four) and the resource from section 3.

## 3. Extra: the table of contents as a resource

In `server.py`, above the import from `tools`, two more imports:

```python
from document import access, outline
from load import HANDBOOK
```

After `withdraw` the function that builds the table of contents:

```python
def table_of_contents(folder=HANDBOOK, role="everyone"):
    """Chapters and sections of the handbook, only what the role may read (as in 5.2)."""
    lines = []
    for file in sorted(folder.glob("*.md")):
        markdown = file.read_text(encoding="utf-8")
        if access(markdown) != role:  # the headings, too, are already content
            continue
        chapter, sections = outline(markdown)
        lines.append(f"- {chapter}")
        lines += [f"  - {title}" for title, _ in sections]
    return "\n".join(lines)
```

And in `build_server`, after `withdraw_request`, the resource:

```python
    @mcp.resource("handbook://contents", name="table_of_contents",
                  description="Chapters and sections of the handbook of Northwind Ltd.",
                  mime_type="text/markdown")
    def contents() -> str:
        return table_of_contents()
```

What is in it:
- A resource is not a tool. The model does not call it, the program reads it, and mostly you decide when. That is why
  it has an address first, `handbook://contents`, and the description is read above all by the human who picks it.
  We chose the beginning `handbook://` ourselves, names of your own are allowed.
- `mime_type` tells the program what it gets: text in Markdown format.
- The server searches with the role `everyone`, that is how it says in `main`. So the table of contents, too, only
  shows files that everyone may read. Who may read a file is in its header, as in 5.2, and `access` reads it from
  there.
- Without the filter the table of contents would contain the chapter "Personnel: HR Only" and its sections, among
  them "Pay Bands" and "Written Warnings". A heading, too, is already content.
- 7 chapters come out, `hr.md` is missing.

To call it up in ollmcp: start it as in part 4 and type `/tm`. Already at the start ollmcp reports "Successfully
connected to northwind with 4 tool(s) and 1 resource(s)/template(s)". `/resources`, short `/res`, shows the list with
address, name, type and description. Any key brings you back to the chat. Don't start typing right away, ollmcp
swallows this first key. Then there are two ways:
- `@handbook://contents` alone on a line: ollmcp reads the resource and attaches it to your next question.
- `@handbook://contents` in the question, for example `@handbook://contents Which chapters does the handbook have?`:
  ollmcp takes the address out of the text and sends content and question together.

In both cases you then see "Read resource 'table_of_contents' (923 chars)" and the beginning of the table of contents.

Measured on 21 December 2026 with ollmcp 0.35.1, thinking phase off with `/tm`, otherwise with the settings of ollmcp:

| Input | Runs | Tool | Answer |
|---|---|---|---|
| `@handbook://contents Which chapters does the handbook have?` | 3 | none | 3 of 3 the 7 chapters in the order of the table of contents, without the sections, twice with the note that each chapter has subtopics such as "Annual Leave" |
| `@handbook://contents Is there a chapter for HR?` | 3 | none | 3 of 3 no dedicated "HR" chapter, plus related chapters such as "Leave and Absence" and "Learning and Development" |
| `@handbook://contents` alone, then "Is there a chapter for HR?" | 1 | none | "The handbook includes several HR-related sections under the Leave and Absence and Learning and Development chapters.", followed by these sections |
| "Which chapters does the handbook have?", without resource | 3 | 3 of 3 `search_handbook`, result `{"answer": "", "sources": []}` | twice "The handbook information is (currently) not available …", once "The handbook does not provide a listed overview of its chapters.", 3 of 3 with the advice to ask HR, twice also to "check the physical copy of the handbook" |

What the measurement shows:
- Without the resource the search does not help here. It finds sections that fit a question, but no section lists the
  chapters. The resource gives the model the outline, and that is in no single section.
- Why the search came back empty shows `decide` in the lesson's folder, three times the same: the model sets
  `in_handbook` to true, gives as evidence the three headings "Learning and Development › Mentoring", "IT and
  Security › Installing Software" and "Learning and Development › Annual Review", and leaves the answer empty. The
  headings are in the sources word for word, so the check lets it through, and an empty answer cites no source. Our
  check tests the evidence, not whether there is an answer at all. One more condition in `decide`, an answer that is
  not empty, would turn this into the usual "not in the handbook".
- In no run does anything from `hr.md` show up, neither "Pay Bands" nor "Probation", "Written Warnings" or "Notice
  Periods". For the role `everyone` this chapter does not exist, and that is exactly what the model answers.
- The physical copy of the handbook the model made up. The handbook says nothing about a printed copy. The search
  returns a checked answer, but what the model in ollmcp makes of it nobody checks. In part 4 it even asked for the
  reason for the leave, and our tool has no such field.
- The wording varies from run to run, because ollmcp does not ask with temperature 0. And without our system prompt
  the answers are long, with lists and a question at the end, as in part 4.

## 4. Trying it out

Measured on 21 December 2026 with the agent from this lesson, unchanged, against the server of the solution. A small
measuring script gave the answer to the question instead of the keyboard. Beforehand the request for 8 to 10 March
2027 was in `leave_requests.jsonl` each time, except where it says "without request":

| Question | Runs | Call | Answer |
|---|---|---|---|
| "Withdraw my leave from 8 March 2027.", `y` | 10 | `withdraw_request({"start": "2027-03-08"})`, question "Withdraw the request for Alex Newman: 8 March 2027 to 10 March 2027 (3 working days)?" | "Your leave from 8 March 2027 to 10 March 2027 has been withdrawn. Your remaining leave balance is now 18 days." |
| the same question, `n` | 5 | as above | "Your leave request from 8 March 2027 is still active as you decided to keep it." |
| the same question, `n`, with `{"not_requested": NO}` from the lesson | 5 | as above | "Your request to withdraw leave from 8 March 2027 has been processed, and the person has decided not to submit the request." |
| the same question, without request | 5 | as above, no question | "It seems there is no leave request recorded for the start date of 8 March 2027. Please check the details and try again." |
| "I don't need the leave from 8 to 10 March 2027 after all.", `y` | 5 | `withdraw_request({"start": "2027-03-08"})`, question as above | "The leave request from 8 to 10 March 2027 has been successfully withdrawn. Your remaining leave balance is now 18 days." |
| "Give me 8 to 10 March 2027 off.", without request, `y` | 5 | `request_leave` as in the video, question "… Submit …?" | "Your leave request for 8 to 10 March 2027 has been processed. It includes 3 working days. You have 15 days of leave remaining." |
| "How many days of leave do I have left?", without request | 3 | `remaining_leave({})` | "You have 18 days of leave remaining." |

After the yes the line has disappeared from `leave_requests.jsonl`, after every no it is still there.

The interesting part is the no again. If you simply take the line from the lesson for withdrawing, the model reads:

```text
{"not_requested": "The person decided not to submit the request."}
```

From that it makes "… has been processed, and the person has decided not to submit the request." five times. That is
wrong: nothing was processed, and the request is still there. With `STAYS` and its own key,
`not_withdrawn`, it says five times correctly: "Your leave request from 8 March 2027 is still active as you decided to
keep it." As in 7.1 and 7.2: a model reads tool results, and often it takes them over almost word for word. That is
why every tool gets its own text for the no.

Put the table next to the one from 7.2. Apart from the no, all answers are word for word the same. The model gets the
same descriptions and the same results. Whether a tool runs in the same program or in a server, it does not notice.
Only after a no does it read something different: in 7.2 the middleware sent its sentence with a prefix of its own,
here it is the result of the tool as JSON.

The indirect sentence "I don't need the leave from 8 to 10 March 2027 after all." behaves as in 7.2, too: the model
understands it as withdrawing and calls the tool, and the server asks you as usual.

## 5. Why do you not have to touch `agent.py`?

The agent does not know the tools from its own code. At the start it asks the server for its list:

```python
async def tools_from(client):
    """All tools that the server offers, connected to LangChain."""
    listing = await client.list_tools()
    return [as_langchain(client, tool) for tool in listing.tools]
```

Name, description and schema come from the server, `as_langchain` connects each tool. So a fourth tool is simply
there at the next start, without a line in `agent.py`. The same with ollmcp: at the start it shows four tools right
away, there, too, you have changed nothing.

The same goes for the question. `ask_in_terminal` shows the text the server sends and, after a yes, answers with
`{"yes": True}`. That fits because your new question uses the same `Confirmation`. If the server asked for something
else, a reason for example, the agent would have to answer differently, too. Then you would have to touch `agent.py`
after all.
