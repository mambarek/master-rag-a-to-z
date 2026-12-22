"""New in 7.4: Corrective RAG by hand. Check the hits, otherwise search wider or anew."""
import argparse
import json
import os
import sys

from pydantic import BaseModel, ValidationError

from assistant import K, NOT_THERE, ROLES, Assistant, numbered
from rerank import CANDIDATES
from tracing import Trace

# In prompts every character counts, every line break too: while this lesson was built, a
# different line break alone already flipped a judgement of the model. A \ at the end of a
# line continues the line in the code, without a line break in the text.
STRICT = """You check search hits in the handbook of Northwind Ltd before someone \
answers a question with them.
relevant: the numbers of the sources that deal with the thing asked about. Sources that \
only contain similar words
but regulate something else do not count. If none fits, the list stays empty."""

LOOSE = """You check search hits in the handbook of Northwind Ltd before someone \
answers a question with them.
The question may contain colloquial language. relevant: the numbers of the sources that \
fit the topic of the question and
help with answering. If none fits, the list stays empty."""

REPHRASE = """The search in the handbook of Northwind Ltd found nothing suitable for a \
question.
Rewrite the question the way a handbook for employees would name the thing: factual \
words
instead of colloquial language, abbreviations written out. Do not invent anything.
search_question: the new question, one sentence."""


class Grade(BaseModel):
    relevant: list[int]  # numbers as in the prompt, from 1


class Rephrased(BaseModel):
    search_question: str


def report(text):
    """Messages go to stderr: in the MCP server, stdout belongs to the protocol."""
    print(text, file=sys.stderr, flush=True)


def ask_for(client, system, message, cls):
    """One call with a JSON schema as in 6.3. Invalid JSON gives None."""
    schema = {"name": cls.__name__.lower(), "schema": cls.model_json_schema()}
    text = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": message}],
        temperature=0,
        response_format={"type": "json_schema", "json_schema": schema},
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
    ).choices[0].message.content
    try:
        return cls.model_validate_json(text)
    except ValidationError:
        return None


def grade(assistant, question, chunks, strict=True, trace=None):
    """Which chunks fit? At most K, numbers from 0, in the order of the search."""
    fitting = []
    if chunks:  # on an empty list we do not ask the model
        trace = trace or Trace()
        with trace.span("grade" if strict else "wider") as data:
            message = f"Sources:\n\n{numbered(chunks)}\n\nQuestion: {question}"
            g = ask_for(assistant.client, STRICT if strict else LOOSE, message, Grade)
            numbers = g.relevant if g else []  # no JSON: none fits
            fitting = sorted({n - 1 for n in numbers if 1 <= n <= len(chunks)})
            data["relevant"] = [n + 1 for n in fitting]  # from 1, as in the prompt
    fitting = fitting[:K]  # we pass on no more than three chunks
    if strict:
        report("grade: fits" if fitting else "grade: none of the three fits")
    elif fitting:
        report("wider: fits at place " + ", ".join(str(n + 1) for n in fitting))
    else:
        report("wider: none of the first ten fits")
    return fitting


def rephrase(assistant, question, trace=None):
    """The question in the words of a handbook. Empty or no JSON gives None."""
    trace = trace or Trace()
    with trace.span("rephrase") as data:
        new = ask_for(assistant.client, REPHRASE, f"Question: {question}", Rephrased)
        search_question = new.search_question.strip() if new else ""
        data["search_question"] = search_question
    if not search_question:
        report("rephrase: no new question")
        return None
    report(f"rephrased: {search_question}")
    return search_question


def find_checked(assistant, question, trace=None):
    """Search, check, otherwise look wider, otherwise search anew, otherwise fall back."""
    ranked = assistant.find(question, trace, count=CANDIDATES)
    first = ranked[:K]
    if grade(assistant, question, first, strict=True, trace=trace):
        return first, "first"
    fitting = grade(assistant, question, ranked, strict=False, trace=trace)
    if fitting:
        return [ranked[n] for n in fitting], "wider"
    new = rephrase(assistant, question, trace)
    if new:
        second = assistant.find(new, trace)
        # checked against the original question, not against the new one
        if grade(assistant, question, second, strict=True, trace=trace):
            return second, "new"
    report("fallback: the first three hits")
    return first, "fallback"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--role", choices=ROLES, default="everyone")
    args = parser.parse_args()
    question = " ".join(args.question) or "Is there a commuter benefit?"
    assistant = Assistant(args.role)
    chunks, way = find_checked(assistant, question)
    text, a = assistant.decide(question, numbered(chunks))
    print(f"Answer:   {text}")
    if text != NOT_THERE:
        for e in a.evidence:
            print(f"Evidence: “{e}”")
    for n, c in enumerate(chunks, 1):
        print(f"[{n}] {c.provenance}")
    print(f"Way: {way}")


if __name__ == "__main__":
    main()
