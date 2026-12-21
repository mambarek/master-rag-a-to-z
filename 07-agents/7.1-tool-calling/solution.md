# Solution 7.1

Measured with qwen3:8b locally via Ollama, temperature 0, Qdrant locally. Every flow came out the same in every
repetition.

## 1. The tool

In `tools.py`, after `RequestArguments`, the model for the argument:

```python
class WithdrawArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: date  # a request can be recognised by its first day, it overlaps with no other
```

In `TOOLS` as the fourth entry:

```python
    describe("withdraw_request", "Withdraws a leave request of the signed-in person, "
             "recognised by its first day. The person is asked beforehand.",
             WithdrawArguments),
```

In the dictionary of `call`:

```python
                 "request_leave": (self.request_leave, RequestArguments),
                 "withdraw_request": (self.withdraw_request, WithdrawArguments)}
```

And in the `Toolbox`, after `request_leave`, the method:

```python
    def withdraw_request(self, start):
        """Check first, then ask. Removed only after a yes."""
        request = next((r for r in requests_of(self.person, self.requests)
                        if r["start"] == start.isoformat()), None)  # None if none matches
        if request is None:
            return {"error": f"No request from {written(start)}."}
        end = date.fromisoformat(request["end"])
        if not self.confirm(f"Withdraw the request from {written(start)} to {written(end)}?"):
            return {"declined": "You said no. The request stays in place."}
        lines = self.requests.read_text(encoding="utf-8").splitlines()
        kept = [line + "\n" for line in lines if json.loads(line) != request]
        self.requests.write_text("".join(kept), encoding="utf-8")
        remaining = account(self.person, self.portal, self.requests)["remaining"]
        withdrawn = {"start": request["start"], "end": request["end"]}
        return {"withdrawn": withdrawn, "remaining": remaining}
```

`agent.py` stays as it is: it sends `TOOLS` along, so the model knows the new tool right away.

What is in it:
- `next` takes the first element from the generator. If none matches, it returns the default, here `None`.
- `requests_of` filters by the signed-in person. A request of another person that starts on the same day is not even
  found.
- Our code builds the question from the request it found, not from a text of the model.
- When removing, we compare whole dictionaries: exactly the line of this request goes, the requests of the others
  stay. `write_text` then writes the file anew.

I also checked the solution with seven tests: with yes, with no, without a matching request, with the request of
another person, with several lines in the file, and the schema without an argument `person`.

## 2. Trying it out

Measured on 21 December 2026, with a request from 1 to 3 March 2027 in `leave_requests.jsonl`, except where it says
"without a request":

| Question | Runs | Call | Answer |
|---|---|---|---|
| "Withdraw my leave from 1 March 2027.", `y` | 10 | `withdraw_request({"start":"2027-03-01"})`, question "Withdraw the request from 1 March 2027 to 3 March 2027?" | "Your leave from 1 March 2027 (1 March to 3 March) has been withdrawn. Your remaining leave balance is now 18 days." |
| the same question, `n` | 5 | as above | "It seems you declined to withdraw your leave request. The request remains active. Let me know if you need further assistance." |
| "I don't need the leave from 1 to 3 March 2027 after all.", `y` | 5 | as above | "Your leave request from March 1 to March 3, 2027, has been successfully withdrawn. Your remaining leave entitlement is now 18 days." |
| "Withdraw my leave from 1 March 2027.", without a request in the file | 5 | as above, no question | "It seems there is no leave request recorded for the start date of 1 March 2027. Please check the details and try again." |
| "Give me 1 to 3 March 2027 off.", with four tools | 5 | `request_leave` as in the video | "Your leave request for 1 to 3 March 2027 has been processed. You have 15 days of leave remaining." |

After the yes the line has gone from `leave_requests.jsonl`, after the no it is still there.

The no is the interesting part. My first text for it was "Not confirmed, the request stays." Five times out of
five the model made this of it: "The withdrawal request for your leave starting on 1 March 2027 has not been
confirmed, and the request remains as it was. Please check with your HR department for further details." That
sounds as if someone else, HR, had still to confirm the withdrawal. But nobody is waiting: you said no yourself. With
"You said no. The request stays in place." the answer is right: "It seems you declined to withdraw your leave
request." Remember: a model reads tool results, and often takes them over almost word for word. Write them clearly,
best the way the answer should sound.

## 3. Why is the description not enough?

The description is a request to the model. Whether it sticks to it is not certain. In part 3 it even passed over a
clear instruction in the system prompt. And from 5.3 you know that a text in the handbook can try to steer the model.
That is why our tool has no argument `person` at all, and `requests_of` filters in the code. So the model can neither
see nor withdraw the requests of others, whatever it wishes for. Security belongs in the code, just like the person,
the rules and the question in the video.
