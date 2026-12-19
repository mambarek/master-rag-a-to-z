# /// script
# requires-python = ">=3.12"
# dependencies = ["openai==3.62.2", "python-dotenv==1.2.4", "sentence-transformers==6.3.0"]
# ///
"""Checks the setup: calls the language model and the embedding model once each."""
import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()  # reads .env if there is one; variables that are already set keep their value
client = OpenAI(
    base_url=os.environ["LLM_BASE_URL"],
    api_key=os.environ.get("LLM_API_KEY", "local"),
)
answer = client.chat.completions.create(
    model=os.environ["LLM_MODEL"],
    messages=[
        {"role": "system", "content": "Answer in one short sentence."},
        {"role": "user", "content": "Why does a company need a handbook?"},
    ],
    temperature=0,
    extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
)
print("Language model:", answer.choices[0].message.content)

model = SentenceTransformer("BAAI/bge-m3")
vector = model.encode("How many days of annual leave do I get?")
print("Embedding model:", len(vector), "numbers")
