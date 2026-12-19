# /// script
# requires-python = ">=3.12"
# dependencies = ["openai==3.62.2", "python-dotenv==1.2.4"]
# ///
"""The same question twice: once without and once with company knowledge."""
import json
import os
import sys
import textwrap

KNOWLEDGE = "All employees of Northwind Ltd have 30 days of annual leave per year."
QUESTION = "How many days of annual leave do I get at Northwind Ltd?"


def build_messages(question, knowledge=None):
    system = "Answer in at most two short sentences."
    if knowledge:
        system += f"\nUse only this knowledge:\n{knowledge}"
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def ask_model(messages):
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()  # variables from .env (lesson 1.2)
    client = OpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.environ.get("LLM_API_KEY", "local"),
    )
    response = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=messages,
        temperature=0,
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
    )
    return response.choices[0].message.content.strip()


if __name__ == "__main__":
    knowledge = KNOWLEDGE if "--with-knowledge" in sys.argv else None
    print(textwrap.fill(ask_model(build_messages(QUESTION, knowledge)), 90))
