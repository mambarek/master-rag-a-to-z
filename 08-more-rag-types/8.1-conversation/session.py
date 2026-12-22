"""New in 8.1, for comparison: the history lives on the server, one thread_id per conversation.

As with the agent in 7.2, a checkpointer stores the state of the graph. InMemorySaver keeps
it in memory only; in production a database would hold it, with a deletion period, and
every thread_id belongs to exactly one signed-in user.
"""
import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from assistant import Assistant, numbered
from conversation import LENGTH, MESSAGES, Message, standalone
from graph import build_graph, find_in_graph


class Conversation(TypedDict):
    message: str  # the new message
    question: str  # how it was understood
    history: Annotated[list, operator.add]  # new entries are added at the end


def build_session(assistant, graph, checkpointer):
    """One node, like the API: rewrite, search, answer, extend the history."""

    def answer(c):
        history = [Message(role=m["role"], text=m["text"][:LENGTH])  # stored in full
                   for m in c["history"][-MESSAGES:]]
        question = standalone(assistant, c["message"], history)
        chunks, _ = find_in_graph(graph, question)
        text, _ = assistant.decide(question, numbered(chunks))
        return {"question": question, "history": [{"role": "user", "text": c["message"]},
                                                  {"role": "assistant", "text": text}]}

    g = StateGraph(Conversation)
    g.add_node("answer", answer)
    g.add_edge(START, "answer")
    g.add_edge("answer", END)
    return g.compile(checkpointer=checkpointer)


def say(session, thread_id, message):
    """One message in one conversation. The checkpointer fetches the history itself."""
    c = session.invoke({"message": message}, {"configurable": {"thread_id": thread_id}})
    return c["question"], c["history"][-1]["text"], len(c["history"])


def main():
    assistant = Assistant()
    session = build_session(assistant, build_graph(assistant), InMemorySaver())
    for thread_id, message in [("1", "What does Northwind reimburse for a hotel in London?"),
                               ("1", "And in Bristol?"), ("2", "And in Bristol?")]:
        question, text, count = say(session, thread_id, message)
        print(f"thread_id {thread_id}, You: {message}")
        if question != message:
            print(f"Understood as: {question}")
        print(f"Assistant: {text}")
        print(f"Stored in conversation {thread_id}: {count} messages\n")


if __name__ == "__main__":
    main()
