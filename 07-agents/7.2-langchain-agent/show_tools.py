"""Shows what the model sees of our tools: name, description and schema."""
import json

from langchain_core.utils.function_calling import convert_to_openai_tool

from tools import TOOLS

for t in TOOLS:
    print(json.dumps(convert_to_openai_tool(t), ensure_ascii=False, indent=2))
