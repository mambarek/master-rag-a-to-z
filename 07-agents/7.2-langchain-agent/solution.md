# Solution 7.2

Measured with qwen3:8b locally via Ollama, temperature 0, Qdrant locally. Every flow came out the same in every
repetition.

## 1. The tool

In `tools.py`, `confirmation` gets one more argument. That way the same function also asks about withdrawing:

```python
def confirmation(name, start, end, action="Submit"):
    """The question to the person, with the name. action is "Submit" or "Withdraw"."""
    days = working_days(start, end)
    unit = "working day" if days == 1 else "working days"
    span = f"{written(start)} to {written(end)} ({days} {unit})"
    return f"{action} the request for {name}: {span}?"
```

Below it the search for the request. You need it three times: in the tool, for `when` and for the text of the
question.

```python
def find_request(person, start, requests=REQUESTS):
    """The request of a person that starts on this day. None if there is none."""
    return next((request for request in requests_of(person, requests)
                 if request["start"] == start.isoformat()), None)
```

After `request_leave`, the tool and the new entry in `TOOLS`:

```python
@tool(description="Withdraws a leave request of the signed-in person, recognised by its "
                  "first day. The person is asked beforehand.")
def withdraw_request(start: date, runtime: ToolRuntime[Context]) -> str:
    context = runtime.context  # the middleware has already asked before the tool runs
    request = find_request(context.person, start, context.requests)
    if request is None:  # here, too, the tool checks itself
        return as_text({"error": f"No request from {written(start)}."})
    lines = context.requests.read_text(encoding="utf-8").splitlines()
    keep = [line + "\n" for line in lines if json.loads(line) != request]
    context.requests.write_text("".join(keep), encoding="utf-8")
    remaining = account(context.person, context.portal, context.requests)["remaining"]
    withdrawn = {"start": request["start"], "end": request["end"]}
    return as_text({"withdrawn": withdrawn, "remaining": remaining})


TOOLS = [search_handbook, remaining_leave, request_leave, withdraw_request]
```

And at the very bottom, like `period`, the check of the date:

```python
def first_day(arguments):
    """start for withdrawing, checked with the schema of the tool. Otherwise None."""
    try:
        return withdraw_request.tool_call_schema.model_validate(arguments).start
    except ValidationError:
        return None
```

What is in it:
- `action="Submit"` is a default value, like `requests=REQUESTS`. Where `confirmation` is already called, nothing
  changes.
- `find_request` only searches among the requests of the signed-in person, because `requests_of` filters by them. A
  request of another person that starts on the same day is not even found.
- `@tool` builds the schema from `start: date`. `runtime` does not go into it, the model only sees `start`.
- When removing, we compare whole dictionaries: exactly the line of this request goes, the others stay.
- The tool checks itself, although `when` has already checked. Why, see section 4.
- `first_day` takes the schema of the tool, just like `period`. So `when` checks the date the same way as the tool.

## 2. The question

In `agent.py`, the import:

```python
from tools import (TOOLS, Context, check_request, confirmation, find_request, first_day,
                   name_of, period)
```

After `DECLINED`, for every tool the text the model reads after a no:

```python
NO = {"request_leave": DECLINED,  # what the model reads after a no, per tool
      "withdraw_request": "You said no. The request stays in place."}
```

After `question_text`, the two functions for the middleware:

```python
def only_if_present(request):
    """Ask only if the request exists. Otherwise the tool reports the error."""
    context = request.runtime.context
    start = first_day(request.tool_call["args"])
    if start is None:  # the date does not fit: the tool reports the error without asking
        return False
    return find_request(context.person, start, context.requests) is not None


def withdrawal_text(call, state, runtime):
    """The text of the question for withdrawing. The end is in the file."""
    context = runtime.context
    request = find_request(context.person, first_day(call["args"]), context.requests)
    start, end = date.fromisoformat(request["start"]), date.fromisoformat(request["end"])
    name = name_of(context.person, context.portal)
    return confirmation(name, start, end, "Withdraw")
```

In `build_agent`, the second entry in `interrupt_on`:

```python
    ask_first = HumanInTheLoopMiddleware(interrupt_on={
        "request_leave": {"allowed_decisions": ["approve", "reject"],
                          "when": only_if_allowed, "description": question_text},
        "withdraw_request": {"allowed_decisions": ["approve", "reject"],
                             "when": only_if_present, "description": withdrawal_text}})
```

And in `ask_agent`, the text after a no, matching the tool:

```python
                else:
                    no = NO[request["name"]]
                    decisions.append({"type": "reject", "message": no})
```

What is in it:
- `only_if_present` is for withdrawing what `only_if_allowed` is for requesting: if there is no request, nobody is
  asked, and the tool reports the error.
- The call only contains the first day. `withdrawal_text` gets the end from the file. So the question shows what
  would really be removed.
- `withdrawal_text` takes the name from the context, like `question_text`, not from the model.
- The middleware only calls `description` when `when` has said yes. That is why `request` is never `None` there.
- Every question carries the name of its tool, `request["name"]`. By it `ask_agent` chooses the text for the no.

I also checked the solution with 12 cases, with a stand-in model and real LangChain: with yes, with no, without
a matching request, without a file, with the request of another person, with several lines in the file, with a wrong
date, with a request that disappears between the question and the answer (after yes and after no), with both
questions in one answer, requesting unchanged, and the schema.

## 3. Trying it out

Measured on 21 December 2026. Beforehand the matching request was in `leave_requests.jsonl` each time, except where it says
"without request":

| Question | Runs | Call | Answer |
|---|---|---|---|
| "Withdraw my leave from 8 March 2027.", `y` | 10 | `withdraw_request({"start": "2027-03-08"})`, question "Withdraw the request for Alex Newman: 8 March 2027 to 10 March 2027 (3 working days)?" | "Your leave from 8 March 2027 to 10 March 2027 has been withdrawn. Your remaining leave balance is now 18 days." |
| the same question, `n` | 5 | as above | "Your request to withdraw leave from 8 March 2027 has been rejected. The request remains in place. Let me know if you need further assistance." |
| the same question, `n`, with `DECLINED` as the text for the no | 5 | as above | "It seems there is no existing leave request to withdraw. Please check if you have submitted a leave request for the specified dates. If you need assistance, let me know." |
| the same question, without request | 5 | as above, no question | "It seems there is no leave request recorded for the start date of 8 March 2027. Please check the details and try again." |
| "I don't need the leave from 8 to 10 March 2027 after all.", `y` | 5 | `withdraw_request({"start": "2027-03-08"})`, question as above | "The leave request from 8 to 10 March 2027 has been successfully withdrawn. Your remaining leave balance is now 18 days." |
| "Give me 8 to 10 March 2027 off.", without request, `y` | 5 | `request_leave` as in the video | "Your leave request for 8 to 10 March 2027 has been processed. It includes 3 working days. You have 15 days of leave remaining." |
| "How many days of leave do I have left?", without request | 3 | `remaining_leave({})` | "You have 18 days of leave remaining." |

After the yes the line has disappeared from `leave_requests.jsonl`, after every no it is still there.

The interesting part is the no again. If you simply take `DECLINED` from the lesson for withdrawing, the model reads:

```text
User rejected the tool call for `withdraw_request` with reason: Not confirmed, nothing was requested.
```

From that it makes "It seems there is no existing leave request to withdraw." five times. That is wrong, the request
is still there. With "You said no. The request stays in place." it says five times "The request remains in place.",
although LangChain puts its own sentence in front. As in 7.1: a model reads tool results, and often it takes them over
almost word for word. That is why every tool gets its own text for the no.

The indirect sentence "I don't need the leave from 8 to 10 March 2027 after all." works, too: the model understands
it as withdrawing and calls the tool, and you are asked as usual. Here, too, the year matters. With "I don't need the
leave from 1 to 3 March after all." the model searches three times for 1 March 2026, and the tool reports "No request
from 1 March 2026." The request stays, nothing goes wrong, but say the year.

One small thing: with the fourth tool, requesting adds "It includes 3 working days." compared with the video. The
list of tools, too, is part of the prompt.

## 4. Why does the tool check again?

`when` checks before the question. Between the question and your answer, however, the file can change, for example
because you have already withdrawn the request in a second window. And `when` runs again when resuming, you know
that from part 4. If it no longer finds the request then, the middleware does not ask, and the tool runs without a
yes, even after a no. That is exactly what I played through in a test: the tool itself finds no request, reports
"No request from 8 March 2027." and removes nothing. If you take the check out of the tool, the test fails. The
middleware decides when to ask. The safety lies in the tool, just as with requesting.
