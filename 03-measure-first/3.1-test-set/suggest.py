# /// script
# requires-python = ">=3.12"
# dependencies = ["openai==3.62.2", "python-dotenv==1.2.4"]
# ///
"""Lets the language model suggest test questions per section. A person sorts them out."""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from load import whole_sections

TASK = """You are helping to build a test set for an assistant
that answers questions about the company handbook.
Write two questions about the section, as employees would ask them in everyday work.
Use your own words, not the wording of the text.
Each question must be answerable from this section alone.
Keywords are one to three words or numbers that appear word for word in the section
and must appear in every correct answer.
Reply only with JSON in this form:
{"questions": [{"question": "...", "reference_answer": "...", "keywords": ["..."]}]}"""


def suggestions(client, section_id, text):
    response = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": TASK},
                  {"role": "user", "content": f"Section {section_id}:\n{text}"}],
        temperature=0.7,
        response_format={"type": "json_object"},
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
    )
    data = json.loads(response.choices[0].message.content)
    for q in data["questions"]:
        yield {"question": q["question"], "sources": [section_id],
               "keywords": q["keywords"], "reference_answer": q["reference_answer"],
               "kind": "rephrased", "origin": "model"}


def main():
    load_dotenv()
    client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                    api_key=os.environ.get("LLM_API_KEY", "local"))
    only = sys.argv[1] if len(sys.argv) > 1 else ""  # for example leave.md
    sections = {k: t for k, t in whole_sections().items() if k.startswith(only)}

    target = Path(__file__).with_name("suggestions.jsonl")
    with target.open("w", encoding="utf-8") as file:
        for n, (section_id, text) in enumerate(sections.items(), 1):
            print(f"[{n}/{len(sections)}] {section_id}", flush=True)
            for entry in suggestions(client, section_id, text):
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"Done: {target.name}")


if __name__ == "__main__":
    main()
