"""New in 9.2: our assistant with DSPy. Instead of a prompt we write a signature: which
fields go in, which come out. DSPy builds the prompt from it by itself.

The search is ours (find from assistant.py), the check of the evidence too.
"""
import os

# Before the first import of DSPy: otherwise it loads a price list from the internet at
# the first call.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import argparse
import json
import time
from pathlib import Path

import dspy
from dotenv import load_dotenv
from dspy.utils.exceptions import AdapterParseError

from assistant import K, NOT_THERE, RULES, Answer, Assistant, numbered, supported
from recorder import line

OPTIMIZED = Path(__file__).with_name("optimized.json")  # written by optimize.py


class HandbookAnswer(dspy.Signature):
    # No docstring: it would become the instruction. signature() sets our rules.
    sources: str = dspy.InputField()
    question: str = dspy.InputField()
    evidence: list[str] = dspy.OutputField()
    in_handbook: bool = dspy.OutputField()
    answer: str = dspy.OutputField()


def signature():
    """The same rules as in assistant.py as the instruction of the signature."""
    return HandbookAnswer.with_instructions(RULES)


def model():
    """Everything explicit: model_type "chat" (otherwise another interface with openai/),
    temperature 0, 2 instead of 3 retries, extra_body as with us."""
    load_dotenv()
    return dspy.LM("openai/" + os.environ["LLM_MODEL"], api_base=os.environ["LLM_BASE_URL"],
                   api_key=os.environ.get("LLM_API_KEY", "local"), model_type="chat",
                   temperature=0, num_retries=2,
                   **json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")))


def set_up(lm):
    """The model for all modules; the cache completely off. Otherwise answers including
    handbook text would lie on the disk, and a measurement would count hits from the cache.
    We keep the adapter: the default is the XMLAdapter. If it cannot read an answer, DSPy
    quietly asks a second time, then in JSON format."""
    dspy.configure(lm=lm)
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)


class HandbookRAG(dspy.Module):
    def __init__(self, find=None):
        super().__init__()
        self.find = find  # without it: the sources come with the question
        self.respond = dspy.Predict(signature())

    def forward(self, question, sources=None):
        if sources is None:
            sources = numbered(self.find(question))
        try:
            a = self.respond(sources=sources, question=question)
        except AdapterParseError:  # unreadable even after the quiet second try
            return dspy.Prediction(text=NOT_THERE, evidence=[], in_handbook=False,
                                   answer="", read_error=True)
        ok = a.in_handbook and supported(a.evidence, sources)  # the code decides
        return dspy.Prediction(text=a.answer if ok else NOT_THERE, evidence=a.evidence,
                               in_handbook=a.in_handbook, answer=a.answer,
                               read_error=False)


def optimized_program(path=OPTIMIZED):
    """The program with the instruction that optimize.py found."""
    if not Path(path).exists():
        raise SystemExit(f"{Path(path).name} is missing: first python optimize.py")
    program = HandbookRAG()
    program.load(str(path))
    if program.respond.lm is not None:  # it would not take our model from model()
        raise SystemExit(f"{Path(path).name} brings a model of its own")
    return program


def entry(h):
    """An entry from lm.history in the format of the recorder from 9.1."""
    usage = h.get("usage") or {}  # empty for a hit from the cache
    details = usage.get("prompt_tokens_details") or {}
    settings = getattr(h.get("request"), "config", None)
    reasoning = getattr(settings, "reasoning", None)  # "off"; what is sent is "none"
    return {"path": "chat/completions (DSPy)",
            "body": {"temperature": getattr(settings, "temperature", None),
                     "reasoning_effort": getattr(reasoning, "effort", None),
                     "messages": h.get("messages")},
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": details.get("cached_tokens"),
            "seconds": 0.0, "aborted": False, "without_usage": not usage}


class DSPyAssistant:
    def __init__(self, role="everyone", program=None):
        self.lm = model()
        set_up(self.lm)
        self.search = Assistant(role)  # our search with the reranker
        self.program = program or HandbookRAG()
        self.read_error = False
        self.seconds = 0.0

    def find(self, question, count=K):
        return self.search.find(question, count=count)

    def decide(self, question, sources):
        start = time.perf_counter()
        p = self.program(question=question, sources=sources)
        self.seconds += time.perf_counter() - start
        self.read_error = p.read_error
        a = Answer(evidence=p.evidence, in_handbook=p.in_handbook, answer=p.answer)
        return p.text, a

    def collect(self):
        """Like Recorder.collect: all calls since the last time. The recorder does not
        reach in here, DSPy has an HTTP path of its own; we count through lm.history."""
        entries = [entry(h) for h in self.lm.history]
        self.lm.history.clear()
        if entries:
            entries[-1]["seconds"] = self.seconds  # measured around the whole call
        self.seconds = 0.0
        return entries


def main():
    p = argparse.ArgumentParser(description="Our assistant with DSPy")
    p.add_argument("command", choices=["ask", "look-inside"])
    p.add_argument("text")
    p.add_argument("--optimized", action="store_true", help="with optimized.json")
    args = p.parse_args()
    assistant = DSPyAssistant(program=optimized_program() if args.optimized else None)
    chunks = assistant.find(args.text)
    text, _ = assistant.decide(args.text, numbered(chunks))
    if args.command == "look-inside":
        dspy.inspect_history(n=1)  # the prompt that DSPy built, and the answer
    print(f"Answer: {text}")
    for n, c in enumerate(chunks, 1):
        print(f"  [{n}] {c.source} › {c.provenance}")
    for e in assistant.collect():
        print(f"  {line(e)}")


if __name__ == "__main__":
    main()
