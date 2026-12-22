"""New in 9.1: what really goes to the model? A hook in the HTTP client keeps every
request.

Both frameworks send their requests through the package httpx. We give them a client of
our own with two hooks (event hooks): one runs before sending, one after the response.
"""
import json
import time

import httpx


class Recorder:
    def __init__(self):
        self.requests = []

    def client(self, transport=None):
        """An httpx.Client with hooks; transport only for tests."""
        hooks = {"request": [self.sent], "response": [self.received]}
        return httpx.Client(timeout=600, transport=transport, event_hooks=hooks)

    def sent(self, request):
        self.finish()  # the last request without a response is over now
        try:
            body = json.loads(request.content)
        except ValueError:
            body = {}
        self.requests.append({"path": request.url.path, "body": body,
                              "start": time.perf_counter()})

    def received(self, response):
        response.read()  # read it first, then the body is there
        entry = self.requests[-1]
        entry["seconds"] = time.perf_counter() - entry.pop("start")
        try:
            usage = response.json().get("usage") or {}
        except ValueError:
            usage = {}
        entry["prompt_tokens"] = usage.get("prompt_tokens")
        details = usage.get("prompt_tokens_details") or {}
        entry["cached_tokens"] = details.get("cached_tokens")  # from the server's cache
        entry["aborted"] = False

    def finish(self):
        """If the last request got no response, for example after a timeout, then without
        tokens. The openai package quietly asks again after that."""
        if self.requests and "start" in self.requests[-1]:
            entry = self.requests[-1]
            entry["seconds"] = time.perf_counter() - entry.pop("start")
            entry.update(prompt_tokens=None, cached_tokens=None, aborted=True)

    def collect(self):
        """All requests so far; after that the list is empty."""
        self.finish()
        requests, self.requests = self.requests, []
        return requests


def line(entry):
    """A request in one line: where to, which settings, how big, how long."""
    b = entry["body"]
    tokens = ("no response" if entry.get("aborted")
              else f"{entry['prompt_tokens']} prompt tokens")
    return (f"POST {entry['path']}  temperature {b.get('temperature', '–')}  "
            f"reasoning_effort {b.get('reasoning_effort', '–')}  "
            f"{tokens}  {entry['seconds']:.1f} s")
