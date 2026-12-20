# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "deepeval==4.3.7",
#     "python-dotenv==1.2.4",
# ]
# ///
"""Lesson 3.4, part 4: deepeval checks the saved answers from 3.3 like tests.

Usage in this folder:
  uv run with_deepeval.py test               four cases as pytest tests (about 1 minute)
  uv run with_deepeval.py measure [no. ...]  five metrics; no numbers: all 74 (about 55 min)
"""
import json
import os
import sys
import time
from pathlib import Path

# Set before the import, otherwise deepeval sends usage data.
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"

import pytest
from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import LocalModel
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from cases import chunks, load, select, without_citations

HERE = Path(__file__).parent
OUTPUT = HERE / "deepeval.jsonl"
TEST_CASES = [1, 29, 39, 64]
THRESHOLD = 0.7
SHORT = {"faithfulness": "Faithf.", "answer_relevancy": "Relev.",
         "context_precision": "Prec.", "context_recall": "Recall",
         "context_relevancy": "C-Relev."}


def judge():
    """The same model as our judge in 3.3, OpenAI-compatible and in JSON mode."""
    extra = json.loads(os.environ.get("LLM_EXTRA_BODY", "{}"))
    return LocalModel(
        model=os.environ["LLM_MODEL"],
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ.get("LLM_API_KEY", "local"),
        temperature=0,
        generation_kwargs={"extra_body": extra,
                           "response_format": {"type": "json_object"}},
    )


def as_test_case(case):
    """The same four cards as with ragas, only with other names."""
    return LLMTestCase(
        input=case["question"],
        actual_output=without_citations(case["answer"]),
        expected_output=case["reference_answer"],
        retrieval_context=chunks(case["context"]),
    )


def metrics(model):
    kind = dict(model=model, include_reason=True, async_mode=False)
    return {
        "faithfulness": FaithfulnessMetric(**kind),
        "answer_relevancy": AnswerRelevancyMetric(**kind),
        "context_precision": ContextualPrecisionMetric(**kind),
        "context_recall": ContextualRecallMetric(**kind),
        "context_relevancy": ContextualRelevancyMetric(**kind),
    }


def grade(metrics, case):
    scores, reasons = {}, {}
    for name, metric in metrics.items():
        try:
            metric.measure(as_test_case(case))
            scores[name], reasons[name] = round(metric.score, 2), metric.reason
        except Exception as error:  # the small model now and then returns broken JSON
            print(f"   {name}: {type(error).__name__}")
            scores[name], reasons[name] = None, None
    return scores, reasons


def line(case, scores, seconds):
    parts = [f"{SHORT[n]} {'   -' if s is None else f'{s:.2f}'}" for n, s in scores.items()]
    start = f"{case['number']:>2} {case['kind']:<10} "
    return start + " ".join(parts) + f" {seconds:.0f} s"


def measure(metrics, cases, path):
    with open(path, "w", encoding="utf-8") as out:
        for case in cases:
            start = time.perf_counter()
            scores, reasons = grade(metrics, case)
            seconds = round(time.perf_counter() - start, 1)
            print(line(case, scores, seconds), flush=True)
            record = {"number": case["number"], "kind": case["kind"], **scores,
                      "seconds": seconds, "reasons": reasons}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


@pytest.mark.parametrize("number", TEST_CASES)
def test_answer(number):
    case = load()[number - 1]
    model = judge()
    assert_test(as_test_case(case), [
        FaithfulnessMetric(threshold=THRESHOLD, model=model, async_mode=False),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=model, async_mode=False),
        ContextualRecallMetric(threshold=THRESHOLD, model=model, async_mode=False),
    ])


def main():
    load_dotenv()
    command, *rest = sys.argv[1:] or ["help"]
    if command == "test":
        # one line per case, the reasons at the end; without plugin, warnings and cache
        quiet = ["-vv", "--no-header", "--tb=no", "-rf", "-p", "no:deepeval",
                 "-p", "no:warnings", "-p", "no:cacheprovider"]
        sys.exit(pytest.main([__file__, *quiet]))
    elif command == "measure":
        cases = select(load(), rest)
        measure(metrics(judge()), cases, OUTPUT)
        print(f"saved in {OUTPUT.name}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
