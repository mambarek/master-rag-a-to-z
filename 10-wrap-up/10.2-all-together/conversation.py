"""New in 8.1: with the history, a follow-up question becomes a question that stands alone."""
import argparse
from typing import Literal

from pydantic import BaseModel, Field

from assistant import ROLES, Assistant, numbered
from crag import ask_for, report
from graph import build_graph, find_in_graph
from tracing import Trace

LENGTH = 1000  # characters per message, the API turns down longer ones
MESSAGES = 6  # the last three exchanges

# First the topic, then the question with this topic: the model settles what the message
# is about before it writes the question.
REWRITE = """You get the history of a conversation about the handbook of Northwind Ltd \
and a new message.
topic: what the new message is about, in a few words. If the message leaves it out, take \
it from the history.
question: the new message as a complete question with this topic that can be understood \
without the history. Do not answer it."""


class Message(BaseModel):
    """One message in the history. There are no roles other than these two."""
    role: Literal["user", "assistant"]
    text: str = Field(max_length=LENGTH)


class Rewritten(BaseModel):
    topic: str  # first: the model commits to what it is about
    question: str


def history_text(history):
    """One line per message, the way a person reads the history."""
    names = {"user": "User", "assistant": "Assistant"}
    return "\n".join(f"{names[m.role]}: {m.text}" for m in history)


def standalone(assistant, message, history, trace=None):
    """The message as a question you understand without the history. No history: itself."""
    if not history:
        return message  # the first message runs as before, without a model call
    trace = trace or Trace()
    with trace.span("rewrite") as data:
        text = f"History:\n{history_text(history)}\n\nNew message: {message}"
        new = ask_for(assistant.client, REWRITE, text, Rewritten)
        question = new.question.strip() if new else ""
        if len(question) > LENGTH:  # longer than a message: probably the history copied out
            question = ""
        data.update(message=message, topic=new.topic if new else None,
                    question=question or message, messages=len(history),
                    invalid=not question)
    if not question:
        report("rewrite: invalid, the message stands")
        return message
    return question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("messages", nargs="+", help="one conversation, in order")
    parser.add_argument("--role", choices=ROLES, default="everyone")
    parser.add_argument("--without", action="store_true", help="each message on its own")
    args = parser.parse_args()
    assistant = Assistant(args.role)
    graph = build_graph(assistant)
    history = []
    for message in args.messages:
        print(f"You: {message}")
        question = message if args.without else standalone(assistant, message, history)
        if question != message:
            print(f"Understood as: {question}")
        chunks, _ = find_in_graph(graph, question)
        text, _ = assistant.decide(question, numbered(chunks))
        print(f"Answer: {text}")
        for n, c in enumerate(chunks, 1):
            print(f"[{n}] {c.provenance}")
        print()
        history = [*history, Message(role="user", text=message[:LENGTH]),
                   Message(role="assistant", text=text[:LENGTH])][-MESSAGES:]


if __name__ == "__main__":
    main()
