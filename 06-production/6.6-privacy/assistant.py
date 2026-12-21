"""The assistant from 6.3. New in 6.5: two caches (cache.py), respond and the --cache
switch. New in 6.6: remember, after the answer: detect personal data, then a rule decides
whether the answer may go into the cache."""
import argparse
import json
import os
import re
import textwrap

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from hybrid import weighted
from index import embedding_text
from personal_data import detect
from rerank import rerank
from tracing import Trace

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
        self.cache = None  # New in 6.5: AnswerCache from cache.py, if set
        self.prompt_cache = None  # New in 6.5: PromptCache from cache.py, if set

    def find(self, question, trace=None):
        """Hybrid search and reranker as in 4.5: the best K chunks."""
        trace = trace or Trace()  # without a trace: one that nobody saves
        with trace.span("search"):
            with trace.span("dense"):
                dense = self.search.dense(question)
            with trace.span("keywords"):
                keywords = self.search.keywords(question)
            ranked = weighted(dense, keywords)
        with trace.span("reranker") as data:
            best = rerank(self.reranker, question, ranked, self.search.chunks)[:K]
            data["found"] = [self.search.chunks[i].provenance for i in best]
        return [self.search.chunks[i] for i in best]

    def parameters(self, question, sources):
        """New in 6.5: all values of the call in one place (PromptCache, timing.py)."""
        schema = {"name": "answer", "schema": Answer.model_json_schema()}
        message = f"Sources:\n\n{sources}\n\nQuestion: {question}"
        return dict(
            model=os.environ["LLM_MODEL"],
            messages=[{"role": "system", "content": RULES},
                      {"role": "user", "content": message}],
            temperature=0,
            response_format={"type": "json_schema", "json_schema": schema},
            extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
        )

    def ask_model(self, question, sources):
        parameters = self.parameters(question, sources)
        text = None
        if self.prompt_cache is not None:
            text = self.prompt_cache.get(parameters)
        if text is None:
            answer = self.client.chat.completions.create(**parameters)
            text = answer.choices[0].message.content
            if self.prompt_cache is not None:
                self.prompt_cache.remember(parameters, text)
        try:
            return Answer.model_validate_json(text)
        except ValidationError:
            return Answer(evidence=[], in_handbook=False, answer="")  # when in doubt: not there

    def decide(self, question, sources, trace=None):
        """The code decides what the user sees, not the model."""
        trace = trace or Trace()
        with trace.span("model") as data:
            a = self.ask_model(question, sources)
            data.update(in_handbook=a.in_handbook, evidence=a.evidence, answer=a.answer)
        with trace.span("check") as data:
            data["supported"] = supported(a.evidence, sources)
        if a.in_handbook and data["supported"]:
            return a.answer, a
        return NOT_THERE, a

    def from_cache(self, question, trace):
        """New in 6.5: the look into the answer cache, as a span of its own in the trace."""
        if self.cache is None:
            return None
        with trace.span("cache") as data:
            lookup = self.cache.search(question)
            data.update(kind=lookup.kind, similarity=lookup.similarity,
                        candidate=lookup.entry["question"] if lookup.entry else None)
        if lookup.kind == "same":  # New in 6.6: word for word a checked question,
            trace.findings = []     # and the cache only holds questions without personal data
        return lookup.entry if lookup.hit else None

    def respond(self, question, trace=None):
        """New in 6.5: first the cache, then search and model. New in 6.6: no longer saves
        itself (remember does that) and also returns the chunks, None on a hit."""
        trace = trace or Trace()
        entry = self.from_cache(question, trace)
        if entry:
            return entry["answer"], entry["evidence"], entry["sources"], None
        chunks = self.find(question, trace)
        text, a = self.decide(question, numbered(chunks), trace)
        evidence = a.evidence if text != NOT_THERE else []
        return text, evidence, [c.provenance for c in chunks], chunks

    def remember(self, question, text, evidence, chunks, trace):
        """New in 6.6: runs after the answer. Detects the personal data in the question and
        saves the answer only if the rule allows it. Returns the reason."""
        if trace.findings is None:
            with trace.span("detect") as data:
                try:
                    trace.findings = detect(question, self.client)
                    data["kinds"] = sorted({f.kind for f in trace.findings})  # never the texts
                except Exception as error:  # model gone or nonsense: not checked
                    data["error"] = type(error).__name__
        if self.cache is None:
            return "without cache"
        if chunks is None:
            return "hit"  # the answer is already in the cache
        from cache import may_cache

        with trace.span("remember") as data:
            allowed, reason = may_cache(trace.findings, text, evidence, chunks)
            if allowed:
                self.cache.save(question, text, evidence, [c.provenance for c in chunks])
            data["reason"] = reason
        return reason


def cache_line(data):
    """New in 6.5: one line for the terminal, what the cache has found."""
    kind, candidate = data["kind"], data["candidate"]
    if kind == "same":
        return f"Cache:    same as “{candidate}”"
    if kind in ("checked", "rejected"):
        return f"Cache:    {kind}, similarity {data['similarity']:.2f} to “{candidate}”"
    if data["similarity"] is None:
        return "Cache:    no candidate (no valid entry)"
    return f"Cache:    no candidate (best similarity {data['similarity']:.2f})"


def wrapped(text, width=86):
    """New in 6.5: wrap long lines for the terminal, indented like the text."""
    return textwrap.fill(text, width, subsequent_indent=" " * 10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--role", choices=ROLES, default="everyone")
    parser.add_argument("--cache", action="store_true", help="with the answer cache")
    args = parser.parse_args()
    question = " ".join(args.question) or "How many days of annual leave do I get per year?"
    assistant = Assistant(args.role)
    if args.cache:
        from cache import AnswerCache

        assistant.cache = AnswerCache(assistant)
    trace = Trace()
    text, evidence, sources, chunks = assistant.respond(question, trace)
    for span in trace.spans:
        if span["name"] == "cache":
            print(wrapped(cache_line(span["data"])))
    print(wrapped(f"Answer:   {text}"))
    for e in evidence:
        print(wrapped(f"Evidence: “{e}”"))
    for n, provenance in enumerate(sources, 1):
        print(f"[{n}] {provenance}")
    trace.finish()
    if args.cache:  # New in 6.6: only after the answer
        reason = assistant.remember(question, text, evidence, chunks, trace)
        if reason == "ok":
            print("Cache:    saved")
        elif reason != "hit":
            print(f"Cache:    not saved ({reason})")


if __name__ == "__main__":
    main()
