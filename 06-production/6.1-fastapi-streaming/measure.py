"""Measures the API: the same answers with and without a stream? When does the first word come?"""
import json
import os
import statistics
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

from ask import events
from assistant import NOT_THERE

BASE = "http://localhost:8080"
COUNT = 20  # the first questions from the test set


def with_stream(client, question):
    """Text, first word and end, all from the same request."""
    start, first, text = time.perf_counter(), None, ""
    with client.stream("POST", "/stream", json={"question": question}) as response:
        for name, data in events(response):
            if name == "text":
                first = first or time.perf_counter() - start
                text += data
    return text, first, time.perf_counter() - start


def main():
    load_dotenv()
    lines = Path("test_set.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(x)["question"] for x in lines][:COUNT]
    headers = {"X-API-Key": os.environ["API_KEY_EVERYONE"]}
    same, first_word, finished = 0, [], []
    with httpx.Client(base_url=BASE, headers=headers, timeout=120) as client:
        for question in questions:
            text, first, end = with_stream(client, question)
            whole = client.post("/answer", json={"question": question}).json()["answer"]
            same += text == whole
            if text != NOT_THERE:  # only real answers: that is where the stream pays off
                first_word.append(first)
                finished.append(end)  # without a stream the user would only now see something
    print(f"same answer as /answer: {same} of {len(questions)}")
    print(f"Median over {len(finished)} answers: "
          f"first word after {statistics.median(first_word):.1f} s, "
          f"finished after {statistics.median(finished):.1f} s")


if __name__ == "__main__":
    main()
