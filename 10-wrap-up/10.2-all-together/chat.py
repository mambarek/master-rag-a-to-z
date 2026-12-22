"""New in 8.1: a conversation with the API in the terminal. The client keeps the history.
New in 8.2: if the answer comes from a query, the chat shows the SQL and the first rows.
New in 10.2: before the first question the chat shows the API's notice, as ask.py has since 6.6.

Start the API first (uv run uvicorn api:app --port 8080), then: uv run python chat.py
An empty input or Ctrl-D ends the conversation.
"""
import argparse
import os
import textwrap

import httpx
from dotenv import load_dotenv

from ask import URL, events, get_notice

MESSAGES = 6  # the API takes no more
LENGTH = 1000  # characters per message, likewise


def next_history(history, message, answer):
    """Message and the answer shown for it added, of these only the last six."""
    new = [*history, {"role": "user", "text": message[:LENGTH]},
           {"role": "assistant", "text": answer[:LENGTH]}]  # otherwise the API turns it down
    return new[-MESSAGES:]


def ask_question(client, message, history, headers):
    """Sends message and history, shows what comes back. Returns question and text."""
    question, text, sources = message, "", []
    request = {"question": message, "history": history}
    with client.stream("POST", URL, json=request, headers=headers, timeout=60) as response:
        if response.status_code != 200:
            response.read()
            try:
                detail = response.json()["detail"]  # for 422 a list of errors
            except ValueError:  # no JSON, for example after the server crashed
                detail = response.text
            if isinstance(detail, list):
                detail = "; ".join(e["msg"] for e in detail)
            raise RuntimeError(f"Error {response.status_code}: {detail}")
        for name, data in events(response):
            if name == "question":
                question = data
                if question != message:
                    print(f"Understood as: {question}")
            elif name == "sources":
                sources = data  # shown after the answer
            elif name == "query":  # new in 8.2
                print(f"Query: {data['sql']}")
                for row in data["rows"][:5]:
                    pairs = zip(data["columns"], row)
                    print("  " + " | ".join(f"{c}={v}" for c, v in pairs))
            elif name == "text":
                if not text:
                    print("Assistant: ", end="")
                text += data
                print(data, end="", flush=True)
    print()
    for n, provenance in enumerate(sources, 1):
        print(f"  [{n}] {provenance}")
    return question, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", default="API_KEY_EVERYONE",
                        help="name of the variable in .env")
    args = parser.parse_args()
    load_dotenv()
    headers = {"X-API-Key": os.environ[args.key]}
    history = []
    with httpx.Client() as client:
        try:
            notice = get_notice(client)  # New in 10.2: before the first question
        except httpx.HTTPError as error:  # API not reachable: as with a question
            notice = None
            print(f"Error: {error!r}")
        if notice:
            for paragraph in notice.splitlines():
                print(textwrap.fill(paragraph, 86, break_on_hyphens=False))
            print()
        while True:
            try:
                message = input("You: ").strip()
            except EOFError:
                break
            if not message:
                break
            try:
                _, text = ask_question(client, message, history, headers)
            except RuntimeError as error:
                print(error)  # the history stays as it was
                continue
            except httpx.HTTPError as error:  # no connection or the stream broke off
                print(f"\nError: {error!r}")
                continue
            history = next_history(history, message, text)


if __name__ == "__main__":
    main()
