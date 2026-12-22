"""New in 6.5: two caches for the assistant.

PromptCache:  same prompt, same answer. Saves the language model,
              the search still runs.
AnswerCache:  similar question, stored answer, with a check step.
              Saves the search as well.

New in 6.6: may_cache, the rule for which answer is stored for everyone.
"""
import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError
from qdrant_client.models import (Distance, FieldCondition, Filter, FilterSelector,
                                  MatchAny, MatchValue, PayloadSchemaType, PointIdsList,
                                  PointStruct, Range, VectorParams)

from assistant import K, NOT_THERE, RULES, plain
from index import embedding_text
from rerank import MODEL as RERANKER

COLLECTION = "answer_cache"  # a collection of its own in Qdrant, next to handbook
GRAY_ZONE = 0.80  # from this similarity on, the language model checks whether the answer fits
EXPIRY = 24 * 3600  # how long an entry stays valid, in seconds: 24 hours
CHECK_RULE = """A cache has stored an answer to an earlier question.
Now a new question comes in.
fits: true only if the stored answer answers everything
the new question asks, because both questions mean the same thing.
If the new question asks for more or for a different detail
(number, place, person, direction), that means false."""
# New in 6.6: sections where the question itself usually reveals something about the person:
# health, family, conflict with the employer, end of employment, salary.
SENSITIVE = frozenset({"Sickness Absence", "Sick Children", "Parental Leave", "Special Leave",
                       "Probation", "Written Warnings", "Notice Periods", "Pay Bands"})
RULE = ("without personal data", sorted(SENSITIVE))  # part of the state, see state_of


def normal(question):
    """Lower case, single spaces, without punctuation at the end."""
    return " ".join(question.casefold().split()).rstrip("?.! ")


def fingerprint(*parts):
    """SHA-256 over all parts, like the IDs from the content in 6.2."""
    text = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def state_of(assistant):
    """The state: everything an answer depends on. If any of it changes,
    no entry is valid any more. The IDs of the chunks the role can see
    cover handbook, permissions and quarantine. New in 6.6: also the rule for
    what may go into the cache; entries under an old rule are no longer valid."""
    model = os.environ["LLM_MODEL"]
    extra = os.environ.get("LLM_EXTRA_BODY", "")
    ids = sorted(assistant.search.ids)
    return fingerprint(model, RULES, extra, K, RERANKER, ids, RULE)[:16]


def cited(answer, evidence, chunks):
    """New in 6.6: the chunks the answer relies on: by number like [2]
    or because a piece of evidence is in it word for word."""
    numbers = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer)
               for n in re.findall(r"\d+", group)}
    return [c for n, c in enumerate(chunks, 1)
            if n in numbers or any(plain(e) and plain(e) in plain(embedding_text(c))
                                   for e in evidence)]


def may_cache(findings, answer, evidence, chunks):
    """New in 6.6: may this answer be stored for everyone with the same role?
    Returns (yes or no, reason). When in doubt, no."""
    if findings is None:
        return False, "not checked"  # the detector has failed
    if findings:
        return False, "personal data"
    if answer == NOT_THERE or not answer.strip():
        return False, "refusal"
    sources = cited(answer, evidence, chunks)
    if not sources:
        return False, "without citation"  # then we do not know whether a section is sensitive
    sensitive = sorted({title for c in sources for title in c.sections} & SENSITIVE)
    if sensitive:
        return False, "sensitive: " + ", ".join(sensitive)
    return True, "ok"


def old_entries(count):
    return "1 old entry" if count == 1 else f"{count} old entries"


class PromptCache:
    """The simplest cache: the key is the fingerprint of all parameters of the call."""

    def __init__(self):
        self.texts = {}  # key -> text the model has written

    def key(self, parameters):
        return fingerprint(parameters)

    def get(self, parameters):
        return self.texts.get(self.key(parameters))

    def remember(self, parameters, text):
        self.texts[self.key(parameters)] = text


class Verdict(BaseModel):
    fits: bool


@dataclass
class Lookup:
    """What the look into the cache found.
    kind: same, checked, rejected or no candidate."""
    kind: str
    similarity: float | None = None
    entry: dict | None = None

    @property
    def hit(self):
        return self.kind in ("same", "checked")


class AnswerCache:
    """Stored answers in Qdrant, per state. Only the best candidate counts."""

    def __init__(self, assistant, collection=COLLECTION):
        self.qdrant = assistant.search.client
        self.model = assistant.search.model
        self.llm = assistant.client
        self.collection = collection
        self.state = state_of(assistant)
        if not self.qdrant.collection_exists(collection):
            self.create()

    def create(self):
        size = len(self.vector("Sample"))
        vectors = VectorParams(size=size, distance=Distance.COSINE)
        self.qdrant.create_collection(self.collection, vectors_config=vectors)
        self.qdrant.create_payload_index(self.collection, "state", PayloadSchemaType.KEYWORD)
        self.qdrant.create_payload_index(self.collection, "time", PayloadSchemaType.FLOAT)

    def vector(self, text):
        return self.model.encode(text, normalize_embeddings=True).tolist()

    def point_id(self, question):
        """Same state and same question: same ID. Saving then overwrites."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, self.state + normal(question)))

    def fits(self, old_question, answer, new_question):
        """The check step: does the stored answer fully answer the new question?"""
        schema = {"name": "verdict", "schema": Verdict.model_json_schema()}
        message = (f"Stored question: {old_question}\n"
                   f"Stored answer: {answer}\n"
                   f"New question: {new_question}")
        text = self.llm.chat.completions.create(
            model=os.environ["LLM_MODEL"],
            messages=[{"role": "system", "content": CHECK_RULE},
                      {"role": "user", "content": message}],
            temperature=0,
            response_format={"type": "json_schema", "json_schema": schema},
            extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
        ).choices[0].message.content
        try:
            return Verdict.model_validate_json(text).fits
        except ValidationError:
            return False  # when in doubt: no hit, the assistant asks again

    def search(self, question, now=None):
        now = time.time() if now is None else now
        valid = Filter(must=[
            FieldCondition(key="state", match=MatchValue(value=self.state)),
            FieldCondition(key="time", range=Range(gte=now - EXPIRY))])
        points = self.qdrant.query_points(self.collection, query=self.vector(question),
                                          query_filter=valid, limit=1).points
        if not points:
            return Lookup("no candidate")
        best, entry = points[0], points[0].payload
        if normal(entry["question"]) == normal(question):
            return Lookup("same", 1.0, entry)
        if best.score < GRAY_ZONE:
            return Lookup("no candidate", best.score)
        if self.fits(entry["question"], entry["answer"], question):
            return Lookup("checked", best.score, entry)
        return Lookup("rejected", best.score, entry)

    def save(self, question, answer, evidence, sources, now=None):
        if answer == NOT_THERE or not answer.strip():
            return False  # do not store a refusal: the handbook can grow
        entry = {"question": question, "answer": answer, "evidence": evidence,
                 "sources": sources, "state": self.state,
                 "time": time.time() if now is None else now}
        self.qdrant.upsert(self.collection, [PointStruct(id=self.point_id(question),
                                                         vector=self.vector(question),
                                                         payload=entry)])
        return True

    def forget(self, question):
        """Deletes the entry for the question. True if there was one."""
        point = self.point_id(question)
        there = bool(self.qdrant.retrieve(self.collection, [point]))
        self.qdrant.delete(self.collection, PointIdsList(points=[point]))
        return there

    def clear(self):
        self.qdrant.delete_collection(self.collection)
        self.create()

    def clean_up(self, valid, now=None):
        """Deletes entries with a foreign state and expired ones. Returns the number."""
        now = time.time() if now is None else now
        known = FieldCondition(key="state", match=MatchAny(any=list(valid)))
        gone = Filter(should=[Filter(must_not=[known]),
                              FieldCondition(key="time", range=Range(lt=now - EXPIRY))])
        count = self.qdrant.count(self.collection, count_filter=gone, exact=True).count
        if count:
            self.qdrant.delete(self.collection, FilterSelector(filter=gone))
        return count
