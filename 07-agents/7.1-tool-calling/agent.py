"""New in 7.1: an agent by hand. The model wishes for tools, we run them."""
import argparse
import json
import os
from datetime import date

from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOLS, Toolbox

MAX_ROUNDS = 5  # this is how often the model may ask for tools at most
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


def cited(text, provenances):
    """Only the sources that the text cites with [1], [2] …, and each only once."""
    sources = []
    for number, provenance in enumerate(provenances, 1):
        if f"[{number}]" in text and provenance not in sources:
            sources.append(provenance)
    return sources


def search_with(assistant):
    """The search from 6.3 for the toolbox: checked answer and cited sources."""
    from assistant import numbered

    def search(question):
        chunks = assistant.find(question)
        text, _ = assistant.decide(question, numbered(chunks))
        return text, cited(text, [c.provenance for c in chunks])
    return search


def ask_agent(client, model, question, toolbox, show=print, extra_body=None):
    """The loop: ask the model, run the tools, give the results back."""
    history = [{"role": "system", "content": rules(toolbox.today)},
               {"role": "user", "content": question}]
    for _ in range(MAX_ROUNDS):
        message = client.chat.completions.create(
            model=model, messages=history, tools=TOOLS, temperature=0,
            extra_body=extra_body or {},
        ).choices[0].message
        if not message.tool_calls:
            return message.content  # no more wishes: this is the answer
        history.append(message.model_dump(exclude_none=True))  # with the tool_calls
        for call in message.tool_calls:
            name, arguments = call.function.name, call.function.arguments
            show(f"→ {name}({arguments})")
            result = toolbox.call(name, arguments)
            show(f"← {result}")
            history.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return NOT_DONE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="+")
    # Who is signed in is decided at the start, not by the model.
    parser.add_argument("--person", default="alex")
    args = parser.parse_args()
    from assistant import Assistant  # loads the models and connects to Qdrant

    load_dotenv()
    client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                    api_key=os.environ.get("LLM_API_KEY", "local"))
    toolbox = Toolbox(args.person, date.today(),
                      lambda text: agreed(input(f"{text} (y/n) ")),
                      search=search_with(Assistant("everyone")))
    answer = ask_agent(client, os.environ["LLM_MODEL"], " ".join(args.question), toolbox,
                       extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")))
    print(f"Answer: {answer}")
    if toolbox.sources:
        print("Sources:")
        for source in toolbox.sources:
            print(f"- {source}")


if __name__ == "__main__":
    main()
