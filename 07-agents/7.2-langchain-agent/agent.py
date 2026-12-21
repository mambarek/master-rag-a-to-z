"""New in 7.2: the same agent as in 7.1, built with LangChain create_agent."""
import argparse
import json
import os
from datetime import date
from uuid import uuid4

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, ModelCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from tools import TOOLS, Context, check_request, confirmation, name_of, period

MAX_ROUNDS = 5  # this is how often the model may answer at most
NOT_DONE = "I did not finish within five rounds."
DECLINED = "Not confirmed, nothing was requested."
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def rules(today):
    """The system prompt. The date is in it, otherwise the model does not know the year."""
    return ("You are the assistant of Northwind Ltd and help the signed-in person.\n"
            f"Today is {WEEKDAYS[today.weekday()]}, {today.isoformat()}.\n"
            "You do not know the rules, deadlines and procedures of the company. For them "
            "you always call search_handbook.\n"
            "Answer briefly and in English.")


def agreed(text):
    """Only a clear yes counts. Anything else, an empty input too, is a no."""
    return text.strip().lower() in ("y", "yes")


def cited(text, provenances):
    """Only the sources that the text cites with [1], [2] …, and each only once."""
    sources = []
    for number, provenance in enumerate(provenances, 1):
        if f"[{number}]" in text and provenance not in sources:
            sources.append(provenance)
    return sources


def search_with(assistant):
    """The search from 6.3 for the tool: checked answer and cited sources."""
    from assistant import numbered

    def search(question):
        chunks = assistant.find(question)
        text, _ = assistant.decide(question, numbered(chunks))
        return text, cited(text, [c.provenance for c in chunks])
    return search


def model():
    """The language model through the OpenAI-compatible interface, as in 7.1."""
    return ChatOpenAI(model=os.environ["LLM_MODEL"], base_url=os.environ["LLM_BASE_URL"],
                      api_key=os.environ.get("LLM_API_KEY", "local"), temperature=0,
                      extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")))


def only_if_allowed(request):
    """Ask only if the rules allow the request. Otherwise the tool declines."""
    context = request.runtime.context
    dates = period(request.tool_call["args"])
    if dates is None:  # the date does not fit: the tool reports the error without asking
        return False
    start, end = dates
    error = check_request(context.person, context.today, start, end, context.portal,
                          context.requests)
    return error is None


def question_text(call, state, runtime):
    """The text of the question, with the person. Only if only_if_allowed said yes."""
    context = runtime.context
    name = name_of(context.person, context.portal)  # from the context, not from the model
    return confirmation(name, *period(call["args"]))


def build_agent(llm, today):
    """Model, tools, rules and two middlewares: round limit and question to the person."""
    ask_first = HumanInTheLoopMiddleware(interrupt_on={"request_leave": {
        "allowed_decisions": ["approve", "reject"], "when": only_if_allowed,
        "description": question_text}})
    limit = ModelCallLimitMiddleware(run_limit=MAX_ROUNDS, exit_behavior="error")
    return create_agent(llm, TOOLS, system_prompt=rules(today), context_schema=Context,
                        middleware=[limit, ask_first], checkpointer=InMemorySaver())


def show_new(messages, shown, show):
    """Show calls and results. After a question to the person a call comes once more."""
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call["id"] not in shown:
                shown.add(call["id"])
                arguments = json.dumps(call["args"], ensure_ascii=False)
                show(f"→ {call['name']}({arguments})")
        if message.type == "tool":
            show(f"← {message.content}")


def ask_agent(agent, question, context, answer, show=print):
    """One run of the agent. If it stops for a question to the person, it goes on after."""
    config = {"configurable": {"thread_id": str(uuid4())},  # a history of its own per question
              "max_concurrency": 1}  # tools one after the other as in 7.1, not at the same time
    given, shown = {"messages": [{"role": "user", "content": question}]}, set()
    try:
        while True:
            for step in agent.stream(given, config, context=context, stream_mode="updates"):
                for content in step.values():
                    if isinstance(content, dict):
                        show_new(content.get("messages", []), shown, show)
            state = agent.get_state(config)
            if not state.interrupts:  # no question open: done
                return state.values["messages"][-1].content
            decisions = []
            for request in state.interrupts[0].value["action_requests"]:
                if answer(request["description"]):
                    decisions.append({"type": "approve"})
                else:
                    decisions.append({"type": "reject", "message": DECLINED})
            given = Command(resume={"decisions": decisions})
    except ModelCallLimitExceededError:
        return NOT_DONE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="+")
    # Who is signed in is decided at the start, not by the model.
    parser.add_argument("--person", default="alex")
    args = parser.parse_args()
    from assistant import Assistant  # loads the models and connects to Qdrant

    load_dotenv()
    today = date.today()
    context = Context(args.person, today, search_with(Assistant("everyone")))
    answer = ask_agent(build_agent(model(), today), " ".join(args.question), context,
                       lambda text: agreed(input(f"{text} (y/n) ")))
    print(f"Answer: {answer}")
    if context.sources:
        print("Sources:")
        for source in context.sources:
            print(f"- {source}")


if __name__ == "__main__":
    main()
