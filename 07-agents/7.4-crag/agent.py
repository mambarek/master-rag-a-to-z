"""New in 7.3: the agent from 7.2 gets its tools from an MCP server."""
import argparse
import asyncio
import json
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from mcp import Client, StdioServerParameters
from mcp.types import ElicitResult

HERE = Path(__file__).parent
# The server runs as a process of its own. We pass these variables on to it (see environment).
LLM_VARIABLES = ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_EXTRA_BODY")
MAX_ROUNDS = 5  # this is how often the model may answer at most
NOT_DONE = "I did not finish within five rounds."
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


def model():
    """The language model through the OpenAI-compatible interface, as in 7.1."""
    return ChatOpenAI(model=os.environ["LLM_MODEL"], base_url=os.environ["LLM_BASE_URL"],
                      api_key=os.environ.get("LLM_API_KEY", "local"), temperature=0,
                      extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")))


def environment():
    """The LLM variables that are set. With them the server uses the same model."""
    return {name: os.environ[name] for name in LLM_VARIABLES if name in os.environ}


def as_langchain(client, tool):
    """The connection: a tool of the server as a tool for LangChain."""
    async def call(**arguments):
        result = await client.call_tool(tool.name, arguments)
        # An error (is_error), too, goes to the model as text, as in 7.1.
        return "\n".join(part.text for part in result.content if part.type == "text")

    # Name, description and schema come from the server, not from a function here.
    return StructuredTool(name=tool.name, description=tool.description,
                          args_schema=tool.input_schema, coroutine=call)


async def tools_from(client):
    """All tools that the server offers, connected to LangChain."""
    listing = await client.list_tools()
    return [as_langchain(client, tool) for tool in listing.tools]


def build_agent(llm, tools, today):
    """Model, tools from the server, rules and the round limit. The server asks the person
    now, so there is no question middleware and no checkpointer any more."""
    limit = ModelCallLimitMiddleware(run_limit=MAX_ROUNDS, exit_behavior="error")
    return create_agent(llm, tools, system_prompt=rules(today), middleware=[limit])


def show_new(messages, shown, show):
    """Show calls and results, every call only once."""
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call["id"] not in shown:
                shown.add(call["id"])
                arguments = json.dumps(call["args"], ensure_ascii=False)
                show(f"→ {call['name']}({arguments})")
        if message.type == "tool":
            show(f"← {message.content}")


def sources_from(messages):
    """The sources from the results of the search, each only once."""
    sources = []
    for message in messages:
        if message.type != "tool":
            continue
        try:
            result = json.loads(message.content)
        except json.JSONDecodeError:  # no JSON, for example an error message of the server
            continue
        if isinstance(result, dict):
            for source in result.get("sources", []):
                if source not in sources:
                    sources.append(source)
    return sources


async def ask_agent(agent, question, show=print):
    """One run of the agent. If the server asks the person, the run waits for the answer."""
    given = {"messages": [{"role": "user", "content": question}]}
    config = {"max_concurrency": 1}  # tools one after the other as in 7.1, not at the same time
    messages, shown = [], set()
    try:
        async for step in agent.astream(given, config, stream_mode="updates"):
            for content in step.values():
                if isinstance(content, dict):
                    new = content.get("messages", [])
                    show_new(new, shown, show)
                    messages += new
    except ModelCallLimitExceededError:
        return NOT_DONE, []
    return messages[-1].content, sources_from(messages)


async def ask_in_terminal(context, params):
    """The server's question in the terminal. Only a clear yes counts, as in 7.2."""
    # input waits for the keyboard. In a thread of its own it does not stop the agent.
    text = await asyncio.to_thread(input, f"{params.message} (y/n) ")
    if agreed(text):
        return ElicitResult(action="accept", content={"yes": True})
    return ElicitResult(action="decline")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="+")
    # Who is signed in is decided at the start of the server, not by the model.
    parser.add_argument("--person", default="alex")
    args = parser.parse_args()

    load_dotenv()
    server = StdioServerParameters(command="uv",
                                   args=["run", "server.py", "--person", args.person],
                                   cwd=HERE, env=environment())
    async with Client(server, elicitation_callback=ask_in_terminal) as client:
        agent = build_agent(model(), await tools_from(client), date.today())
        answer, sources = await ask_agent(agent, " ".join(args.question))
    print(f"Answer: {answer}")
    if sources:
        print("Sources:")
        for source in sources:
            print(f"- {source}")


if __name__ == "__main__":
    asyncio.run(main())
