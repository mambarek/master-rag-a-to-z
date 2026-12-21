"""New in 7.1: a single call with tools. What does the model return?"""
import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from tools import TOOLS

load_dotenv()
client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                api_key=os.environ.get("LLM_API_KEY", "local"))
answer = client.chat.completions.create(
    model=os.environ["LLM_MODEL"],
    messages=[{"role": "user", "content": "How many days of leave do I have left?"}],
    tools=TOOLS,  # new: the tools with name, description and schema
    temperature=0,
    extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
)
choice = answer.choices[0]
print("finish_reason:", choice.finish_reason)
print("content:      ", repr(choice.message.content))
for call in choice.message.tool_calls or []:
    print("tool_call:    ", call.id, call.function.name, call.function.arguments)
