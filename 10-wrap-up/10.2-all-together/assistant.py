"""The assistant from 6.3. New in 6.5: two caches (cache.py), respond and the --cache
switch. New in 6.6: remember, after the answer: detect personal data, then a rule decides
whether the answer may go into the cache. New in 6.7: order with all ranks; the trace saves
the candidates and the tokens. New in 10.2: order and find with count (CRAG, 7.4); remember
always detects, the message too; decide: empty means not there."""
import argparse
import json
import os
import re
import textwrap
from dataclasses import dataclass

import numpy as np

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from hybrid import ranking, rescale, weighted
from index import embedding_text, point_id
from personal_data import detect, items_from
from rerank import CANDIDATES, rerank_with_scores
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


@dataclass
class Ordering:
    """New in 6.7: everything the search knows about the chunks (indexes in search.chunks)."""
    dense: np.ndarray       # cosine similarity per chunk
    keywords: np.ndarray    # BM25 score per chunk
    mix_scores: np.ndarray  # the mix of both, as weighted in hybrid.py
    mix: list               # indexes, best first
    reranker: dict          # candidate -> score, in the reranker's order
    selection: list         # the first K after the reranker: they go into the prompt
                            # (New in 10.2: or as many as requested)


def key(chunk):
    """New in 6.7: source and section, the way the test set writes them."""
    return f"{chunk.source}#{chunk.sections[0]}"


def rank(order, i):
    """The place of i in an order, from 1."""
    return list(order).index(i) + 1


def place(o, i):
    """New in 6.7: rank and score of a chunk in every column. None means: does not appear
    there (no shared word, not a candidate of the reranker)."""
    k = o.keywords[i]
    return {
        "dense": [rank(ranking(o.dense), i), round(float(o.dense[i]), 3)],
        "keywords": [rank(ranking(o.keywords), i) if k > 0 else None, round(float(k), 3)],
        "mix": [rank(o.mix, i), round(float(o.mix_scores[i]), 3)],
        "reranker": [rank(o.reranker, i), round(o.reranker[i], 3)] if i in o.reranker
        else [None, None],
    }


def candidates(o, chunks):
    """New in 6.7: the reranker's candidates for the trace, with all ranks."""
    return [{"chunk": key(chunks[i]), "id": point_id(chunks[i])[:6], **place(o, i)}
            for i in o.reranker]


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

    def order(self, question, trace=None, count=K):
        """New in 6.7: hybrid search and reranker as in 4.5, but with all scores.
        New in 10.2: count chunks in the selection, at most the reranker's
        candidates."""
        trace = trace or Trace()  # without a trace: one that nobody saves
        with trace.span("search"):
            with trace.span("dense"):
                dense = self.search.dense(question)
            with trace.span("keywords"):
                keywords = self.search.keywords(question)
            ranked = weighted(dense, keywords)
            mix_scores = 0.9 * rescale(dense) + 0.1 * rescale(keywords)  # as in weighted
        with trace.span("reranker") as data:
            new, scores = rerank_with_scores(self.reranker, question, ranked,
                                             self.search.chunks)
            reranker = {i: scores[i] for i in new[:len(scores)]}
            selection = new[:min(count, CANDIDATES)]
            o = Ordering(dense, keywords, mix_scores, ranked, reranker, selection)
            data["found"] = [self.search.chunks[i].provenance for i in o.selection]
            data["candidates"] = candidates(o, self.search.chunks)
        return o

    def find(self, question, trace=None, count=K):
        """The best K chunks. New in 6.7: through order, the trace knows the candidates.
        New in 10.2: or count chunks, as in 7.4 for CRAG."""
        return [self.search.chunks[i] for i in self.order(question, trace, count).selection]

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
        """New in 6.7: also returns the tokens of the call, None = unknown. Not on the
        object: in the API all requests of a role share one assistant."""
        parameters = self.parameters(question, sources)
        text, usage = None, None
        if self.prompt_cache is not None:
            text = self.prompt_cache.get(parameters)
        if text is None:
            answer = self.client.chat.completions.create(**parameters)
            text = answer.choices[0].message.content
            if getattr(answer, "usage", None):  # New in 6.7: what the call costs
                usage = {"prompt_tokens": answer.usage.prompt_tokens,
                         "completion_tokens": answer.usage.completion_tokens}
            if self.prompt_cache is not None:
                self.prompt_cache.remember(parameters, text)
        try:
            return Answer.model_validate_json(text), usage
        except ValidationError:  # when in doubt: not there
            return Answer(evidence=[], in_handbook=False, answer=""), usage

    def decide(self, question, sources, trace=None):
        """The code decides what the user sees, not the model."""
        trace = trace or Trace()
        with trace.span("model") as data:
            a, usage = self.ask_model(question, sources)
            data.update(in_handbook=a.in_handbook, evidence=a.evidence, answer=a.answer)
            u = usage or {}  # New in 6.7: from the prompt cache there are none
            data.update(prompt_tokens=u.get("prompt_tokens"),
                        completion_tokens=u.get("completion_tokens"))
        with trace.span("check") as data:
            data["supported"] = supported(a.evidence, sources)
        if a.in_handbook and data["supported"] and a.answer.strip():  # New in 10.2: never empty
            return a.answer, a
        return NOT_THERE, a

    def from_cache(self, question, trace):
        """New in 6.5: the look into the answer cache, as a span of its own in the trace.
        New in 10.2: detection runs afterwards even for "same": the message can contain
        personal data, even if the question is in the cache word for word."""
        if self.cache is None:
            return None
        with trace.span("cache") as data:
            lookup = self.cache.search(question)
            data.update(kind=lookup.kind, similarity=lookup.similarity,
                        candidate=lookup.entry["question"] if lookup.entry else None)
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

    def remember(self, question, text, evidence, chunks, trace, message=None, block=None):
        """New in 6.6: runs after the answer. Detects the personal data in the question and
        saves the answer only if the rule allows it. Returns the reason.
        New in 10.2: also detects in the message as the user wrote it; a block (such as
        "route evaluate") forbids saving, with the reason in the trace."""
        if trace.items is None:
            texts = list(dict.fromkeys([message or question, question]))  # each text once
            with trace.span("detect") as data:
                try:
                    items, kinds = [], set()
                    for t in texts:
                        findings = detect(t, self.client)
                        items += items_from(t, findings)
                        kinds |= {f.kind for f in findings}
                    trace.items = list(dict.fromkeys(items))
                    data["kinds"] = sorted(kinds)  # never the texts
                except Exception as error:  # model gone or nonsense: not checked
                    data["error"] = type(error).__name__
        if self.cache is None:
            return "without cache"
        if block:
            with trace.span("remember") as data:
                data["reason"] = block
            return block
        if chunks is None:
            return "hit"  # the answer is already in the cache
        from cache import may_cache

        with trace.span("remember") as data:
            allowed, reason = may_cache(trace.items, text, evidence, chunks)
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
        from pipeline import COLLECTION  # New in 10.2: its own, never the one from 6.5

        assistant.cache = AnswerCache(assistant, COLLECTION)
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
