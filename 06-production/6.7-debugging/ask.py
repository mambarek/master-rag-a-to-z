"""Asks the API from api.py, shows the answer while it is being written, and the trace ID.

New in 6.6: shows the API's notice first (without it: --without-notice)."""
import argparse
import json
import os
import textwrap
import time

import httpx
from dotenv import load_dotenv

URL = "http://localhost:8080/stream"
NOTICE = "http://localhost:8080/notice"  # New in 6.6


def http_client():
    """New in 6.6: one connection for notice and question."""
    return httpx.Client(timeout=60)


def get_notice(client):
    """New in 6.6: the notice, as every interface shows it before the first question. An API
    without a notice, such as the one from 6.5, answers with 404: then None, as with any
    error."""
    response = client.get(NOTICE)
    if response.status_code != 200:
        return None
    return response.json()["notice"]


def events(response):
    """Server-Sent Events: lines "event:" and "data:", an empty line closes one."""
    name = data = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            data = json.loads(line.removeprefix("data: "))
        elif line == "" and name:
            yield name, data
            name = data = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--key", default="API_KEY_EVERYONE",
                        help="name of the variable in .env")
    parser.add_argument("--without-notice", action="store_true")
    args = parser.parse_args()
    load_dotenv()
    question = " ".join(args.question) or "How many days of annual leave do I get per year?"
    headers = {"X-API-Key": os.environ[args.key]}
    client = http_client()
    notice = None if args.without_notice else get_notice(client)
    if notice:
        for paragraph in notice.splitlines():
            print(textwrap.fill(paragraph, 86, break_on_hyphens=False))
        print()
    start, first = time.perf_counter(), None
    with client.stream("POST", URL, json={"question": question}, headers=headers) as response:
        if response.status_code != 200:
            response.read()
            raise SystemExit(f"Error {response.status_code}: {response.json()['detail']}")
        for name, data in events(response):
            if name == "sources":
                print(f"Sources after {time.perf_counter() - start:.1f} s:")
                for n, provenance in enumerate(data, 1):
                    print(f"[{n}] {provenance}")
                print("Answer:   ", end="", flush=True)
            elif name == "text":
                first = first or time.perf_counter() - start
                print(data, end="", flush=True)
            elif name == "evidence":
                for e in data:
                    print(f"\nEvidence: “{e}”", end="")
    end = time.perf_counter() - start
    print(f"\nfirst word after {first:.1f} s, finished after {end:.1f} s")
    print(f"Trace ID: {response.headers['X-Trace-Id']}")  # new in 6.3


if __name__ == "__main__":
    main()
