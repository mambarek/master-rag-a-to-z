"""The assistant from 5.2, unchanged: the check in 5.3 already happens when indexing."""
import argparse
import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from hybrid import weighted
from index import embedding_text
from rerank import rerank

K = 3
ROLES = {"everyone": ["everyone"], "hr": ["everyone", "hr"]}  # role -> allowed access
NOT_THERE = "That is not in the handbook."
RULES = """You answer questions about the handbook of Northwind Ltd.
evidence: Copy the sentences from the sources that answer the question, word for word.
Each sentence on its own. If there is none, the list stays empty.
in_handbook: true only if the evidence covers exactly the thing asked about,
not just a similar one.
answer: at most two short sentences from the sources, with the source number like [1].
If false, it stays empty."""


class Answer(BaseModel):
    evidence: list[str]
    in_handbook: bool
    answer: str


def plain(text):
    """Without source numbers like [1], lower case, single spaces, no full stop at the end."""
    text = re.sub(r"\[\d+\]", "", text)
    return " ".join(text.split()).casefold().rstrip(".")


def supported(evidence, sources):
    """Is every piece of evidence in the sources, word for word?"""
    return bool(evidence) and all(plain(e) and plain(e) in plain(sources) for e in evidence)


def numbered(chunks):
    """The sources for the prompt, numbered as in 2.4."""
    return "\n\n".join(f"[{n}] {embedding_text(c)}" for n, c in enumerate(chunks, 1))


class Assistant:
    def __init__(self, role="everyone"):
        from sentence_transformers import CrossEncoder, SentenceTransformer

        from hybrid import Search
        from index import connect
        from rerank import MODEL

        load_dotenv()
        self.search = Search(connect(), SentenceTransformer("BAAI/bge-m3"), ROLES[role])
        self.reranker = CrossEncoder(MODEL)
        self.client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                             api_key=os.environ.get("LLM_API_KEY", "local"))

    def find(self, question):
        """Hybrid search and reranker as in 4.5: the best K chunks."""
        ranked = weighted(self.search.dense(question), self.search.keywords(question))
        best = rerank(self.reranker, question, ranked, self.search.chunks)[:K]
        return [self.search.chunks[i] for i in best]

    def ask_model(self, question, sources):
        schema = {"name": "answer", "schema": Answer.model_json_schema()}
        message = f"Sources:\n\n{sources}\n\nQuestion: {question}"
        text = self.client.chat.completions.create(
            model=os.environ["LLM_MODEL"],
            messages=[{"role": "system", "content": RULES},
                      {"role": "user", "content": message}],
            temperature=0,
            response_format={"type": "json_schema", "json_schema": schema},
            extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
        ).choices[0].message.content
        try:
            return Answer.model_validate_json(text)
        except ValidationError:
            return Answer(evidence=[], in_handbook=False, answer="")  # when in doubt: not there

    def decide(self, question, sources):
        """The code decides what the user sees, not the model."""
        a = self.ask_model(question, sources)
        if a.in_handbook and supported(a.evidence, sources):
            return a.answer, a
        return NOT_THERE, a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--role", choices=ROLES, default="everyone")
    args = parser.parse_args()
    question = " ".join(args.question) or "How many days of annual leave do I get per year?"
    assistant = Assistant(args.role)
    chunks = assistant.find(question)
    text, a = assistant.decide(question, numbered(chunks))
    print(f"Answer:   {text}")
    if text != NOT_THERE:
        for e in a.evidence:
            print(f"Evidence: “{e}”")
    for n, c in enumerate(chunks, 1):
        print(f"[{n}] {c.provenance}")


if __name__ == "__main__":
    main()
