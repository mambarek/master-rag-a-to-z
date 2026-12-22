"""Asks the API from api.py, shows the answer while it is being written, and the trace ID."""
import argparse
import json
import os
import time

import httpx
from dotenv import load_dotenv

URL = "http://localhost:8080/stream"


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
    args = parser.parse_args()
    load_dotenv()
    question = " ".join(args.question) or "How many days of annual leave do I get per year?"
    headers = {"X-API-Key": os.environ[args.key]}
    start, first = time.perf_counter(), None
    with httpx.stream("POST", URL, json={"question": question}, headers=headers,
                      timeout=60) as response:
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
