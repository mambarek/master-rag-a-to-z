# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "openai==3.68.0",
#     "python-dotenv==1.2.4",
#     "ragas==0.4.4",
#     "sentence-transformers==6.3.0",
# ]
# ///
"""Solution 3.4: Faithfulness with examples from our own domain, compared case by case.

Usage in this folder: uv run solution.py   (about 8 minutes)
"""
import asyncio
import math
import os

# Set before the import, otherwise ragas sends usage data. Only "true" counts.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

from dotenv import load_dotenv
from ragas.metrics.collections import Faithfulness
from ragas.metrics.collections.faithfulness.util import (
    NLIStatementInput,
    NLIStatementOutput,
    StatementFaithfulnessAnswer,
    StatementGeneratorInput,
    StatementGeneratorOutput,
)

from cases import chunks, load, without_citations
from side_by_side import RAGAS, print_changed, read
from with_ragas import judge

# Invented rules in the style of the handbook, on purpose not from the handbook:
# the examples show the judge the kind of text, they must not give away answers.
LEASE = ("You can lease a bike worth up to £2,000. The monthly rate comes off your gross "
         "salary. Request the lease in the HR portal under \"Benefits\".")

SPLIT_EXAMPLES = [
    (StatementGeneratorInput(
        question="Can I lease a bike through work?",
        answer="Yes. " + LEASE),
     StatementGeneratorOutput(statements=[
         "Employees can lease a bike through work.",
         "A leased bike can be worth up to £2,000.",
         "The monthly rate for a leased bike comes off the gross salary.",
         "A bike lease is requested in the HR portal under \"Benefits\"."])),
    # our rule from 3.3: if the sources lack the information, this answer is right
    (StatementGeneratorInput(
        question="Is there a staff gym?",
        answer="That is not in the handbook."),
     StatementGeneratorOutput(statements=[
         "The handbook sections given say nothing about a staff gym."])),
]

CHECK_EXAMPLES = [
    (NLIStatementInput(
        context=LEASE + " A lease runs for 36 months.\n"
                        "The canteen is open from 11:30 to 14:00.",
        statements=[
            "A leased bike can be worth up to £2,000.",
            "The monthly rate for a leased bike comes off the net salary.",
            "A bike lease runs for three years.",
            "The team lead has to approve a bike lease.",
            "The handbook sections given say nothing about a staff gym."]),
     NLIStatementOutput(statements=[
         StatementFaithfulnessAnswer(
             statement="A leased bike can be worth up to £2,000.",
             reason="The context gives £2,000 as the limit.", verdict=1),
         StatementFaithfulnessAnswer(
             statement="The monthly rate for a leased bike comes off the net salary.",
             reason="The context says gross salary, not net salary.", verdict=0),
         StatementFaithfulnessAnswer(
             statement="A bike lease runs for three years.",
             reason="The context says 36 months, which is three years.", verdict=1),
         StatementFaithfulnessAnswer(
             statement="The team lead has to approve a bike lease.",
             reason="The context only says to request the lease in the HR portal; "
                    "it does not mention the team lead.", verdict=0),
         StatementFaithfulnessAnswer(
             statement="The handbook sections given say nothing about a staff gym.",
             reason="Neither the lease nor the canteen section mentions a gym.",
             verdict=1)])),
]


def own_examples(metric):
    """Replaces the examples of both prompts; the instructions stay as they are."""
    metric.statement_generator_prompt.examples = SPLIT_EXAMPLES
    metric.nli_statement_prompt.examples = CHECK_EXAMPLES


async def faithfulness(metric, cases):
    scores = {}
    for case in cases:
        try:
            result = await metric.ascore(user_input=case["question"],
                                         response=without_citations(case["answer"]),
                                         retrieved_contexts=chunks(case["context"]))
            score = None if math.isnan(result.value) else round(result.value, 2)
        except Exception as error:  # the small model now and then returns broken JSON
            print(f"   case {case['number']}: {type(error).__name__}")
            score = None
        scores[case["number"]] = {"faithfulness": score}
        print(f"{case['number']:>2} {case['kind']:<10} {score}", flush=True)
    return scores


async def main():
    load_dotenv()
    metric = Faithfulness(llm=judge())
    own_examples(metric)
    new = await faithfulness(metric, load())
    print("\nExample run (ragas examples) against our own examples:")
    print_changed(read(RAGAS), new)


if __name__ == "__main__":
    asyncio.run(main())
