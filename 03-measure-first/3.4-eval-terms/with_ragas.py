# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "openai==3.68.0",
#     "python-dotenv==1.2.4",
#     "ragas==0.4.4",
#     "sentence-transformers==6.3.0",
# ]
# ///
"""Lesson 3.4, parts 2 and 3: ragas measures the saved answers from lesson 3.3.

Usage in this folder:
  uv run with_ragas.py measure [no. ...] [--with-numbers]  no numbers: all 74 (about 20 min)
  uv run with_ragas.py statements no. [--with-numbers]     how Faithfulness calculates
"""
import asyncio
import json
import math
import os
import sys
import textwrap
import time
from pathlib import Path

# Set before the import, otherwise ragas sends usage data. Only "true" counts.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from ragas.metrics.collections.faithfulness.util import (
    NLIStatementInput,
    NLIStatementOutput,
    NLIStatementPrompt,
    StatementGeneratorInput,
    StatementGeneratorOutput,
    StatementGeneratorPrompt,
)

from cases import chunks, load, select, without_citations

HERE = Path(__file__).parent
OUTPUT = HERE / "ragas.jsonl"
SHORT = {"faithfulness": "Faithfulness", "answer_relevancy": "Relevancy",
         "context_precision": "Precision", "context_recall": "Recall"}


def judge():
    """The same model as our judge in 3.3, addressed in the OpenAI-compatible way."""
    client = AsyncOpenAI(base_url=os.environ["LLM_BASE_URL"],
                         api_key=os.environ.get("LLM_API_KEY", "local"))
    extra = json.loads(os.environ.get("LLM_EXTRA_BODY", "{}"))
    return llm_factory(os.environ["LLM_MODEL"], client=client,
                       temperature=0, extra_body=extra)


def metrics(llm, embeddings):
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def grade(metrics, case, with_numbers=False):
    question, reference = case["question"], case["reference_answer"]
    answer = case["answer"] if with_numbers else without_citations(case["answer"])
    context = chunks(case["context"])
    inputs = {
        "faithfulness": dict(user_input=question, response=answer,
                             retrieved_contexts=context),
        "answer_relevancy": dict(user_input=question, response=answer),
        "context_precision": dict(user_input=question, reference=reference,
                                  retrieved_contexts=context),
        "context_recall": dict(user_input=question, retrieved_contexts=context,
                               reference=reference),
    }
    scores = {}
    for name, metric in metrics.items():
        try:
            score = (await metric.ascore(**inputs[name])).value
        except Exception as error:  # the small model now and then returns broken JSON
            print(f"   {name}: {type(error).__name__}")
            score = None
        scores[name] = None if score is None or math.isnan(score) else round(score, 2)
    return scores


def line(case, scores, seconds):
    parts = [f"{SHORT[n]} {'   -' if s is None else f'{s:.2f}'}" for n, s in scores.items()]
    start = f"{case['number']:>2} {case['kind']:<10}  "
    return start + "  ".join(parts) + f"  {seconds:.0f} s"


async def measure(metrics, cases, path, with_numbers=False):
    with open(path, "w", encoding="utf-8") as out:
        for case in cases:
            start = time.perf_counter()
            scores = await grade(metrics, case, with_numbers)
            seconds = round(time.perf_counter() - start, 1)
            print(line(case, scores, seconds), flush=True)
            record = {"number": case["number"], "kind": case["kind"], **scores,
                      "seconds": seconds}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


def wrap(text, indent="", following=None):
    following = indent if following is None else following
    print(textwrap.fill(text, width=80, initial_indent=indent, subsequent_indent=following))


async def statements(llm, case, with_numbers=False):
    """The two steps of Faithfulness one by one: split, then check every statement."""
    answer = case["answer"] if with_numbers else without_citations(case["answer"])
    step1 = StatementGeneratorPrompt().to_string(
        StatementGeneratorInput(question=case["question"], answer=answer))
    split = await llm.agenerate(step1, StatementGeneratorOutput)

    step2 = NLIStatementPrompt().to_string(NLIStatementInput(
        context="\n".join(chunks(case["context"])), statements=split.statements))
    verdicts = (await llm.agenerate(step2, NLIStatementOutput)).statements

    wrap(f"Question: {case['question']}")
    wrap(f"Answer: {answer}")
    print()
    for verdict in verdicts:
        label = "yes" if verdict.verdict else "no"
        wrap(f"{label:<6}{verdict.statement}", following=" " * 6)
        wrap(verdict.reason, indent=" " * 6)
    supported = sum(1 for verdict in verdicts if verdict.verdict)
    share = supported / len(verdicts) if verdicts else math.nan
    print(f"\nFaithfulness: {supported} of {len(verdicts)} statements supported "
          f"= {share:.2f}")
    return share


def main():
    load_dotenv()
    command, *rest = sys.argv[1:] or ["help"]
    with_numbers = "--with-numbers" in rest
    numbers = [n for n in rest if n != "--with-numbers"]
    if command == "measure":
        cases = select(load(), numbers)
        embeddings = HuggingFaceEmbeddings(model="BAAI/bge-m3")
        tools = metrics(judge(), embeddings)
        asyncio.run(measure(tools, cases, OUTPUT, with_numbers))
        print(f"saved in {OUTPUT.name}")
    elif command == "statements" and numbers:
        case = select(load(), numbers[:1])[0]
        asyncio.run(statements(judge(), case, with_numbers))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
