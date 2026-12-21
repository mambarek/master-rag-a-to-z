"""New in 6.6: measures how much personal data a method finds in the test questions.

    uv run python measure_detection.py rules | model | both | presidio [--data FILE]

Without --data it measures on the test set. An item counts as found if every letter and
digit of all its occurrences in the question would be masked; otherwise a rest like
"Kowal<NAME>" would remain. A false alarm is a finding that touches no item.
"""
import argparse
import json
import os
import re
import statistics
import time
from pathlib import Path

from personal_data import KINDS, Finding, by_model, by_rules, detect

HERE = Path(__file__).parent
TEST_SET = HERE / "personal_data_test_set.jsonl"
THRESHOLD = 0.35  # Presidio: findings with a lower score are dropped
MAPPING = {"PERSON": "NAME", "EMAIL_ADDRESS": "EMAIL", "PHONE_NUMBER": "PHONE",
           "IBAN_CODE": "IBAN", "DATE_TIME": "DATE_OF_BIRTH", "LOCATION": "ADDRESS",
           "UK_POSTCODE": "ADDRESS", "EMPLOYEE_NUMBER": "EMPLOYEE_NUMBER"}


def load(path):
    """One question per line; files without items (test_set.jsonl, for example) get an
    empty list: there every finding is a false alarm."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    for row in rows:
        row.setdefault("items", [])
    return rows


def places(question, wording):
    """All places where the wording stands in the question."""
    return [(m.start(), m.end()) for m in re.finditer(re.escape(wording), question)]


def found(question, wording, findings):
    spots = places(question, wording)
    return bool(spots) and all(
        any(f.start <= i < f.end for f in findings)
        for start, end in spots
        for i in range(start, end) if question[i].isalnum())


def evaluate(rows, findings_per_question):
    per_kind = {kind: [0, 0] for kind in KINDS}
    false_alarms, missed = [], []
    masked = without_item = 0
    for row, findings in zip(rows, findings_per_question, strict=True):
        question = row["question"]
        findings = list({(f.start, f.end): f for f in findings}.values())  # each place once
        spots = []
        for item in row["items"]:
            spots += places(question, item["text"])
            per_kind[item["kind"]][1] += 1
            if found(question, item["text"], findings):
                per_kind[item["kind"]][0] += 1
            else:
                missed.append((item["text"], item["kind"]))
        for f in findings:
            if not any(f.start < end and start < f.end for start, end in spots):
                false_alarms.append((question[f.start:f.end], f.kind))
        chars = {i for f in findings for i in range(f.start, f.end)}
        masked += len(chars)
        without_item += sum(1 for i in chars
                            if not any(start <= i < end for start, end in spots))
    return {"per_kind": {kind: tuple(n) for kind, n in per_kind.items()},
            "false_alarms": false_alarms, "missed": missed,
            "over_masked": without_item / masked if masked else 0.0}


def from_presidio(results):
    return [Finding(r.start, r.end, MAPPING.get(r.entity_type, r.entity_type))
            for r in results]


def build_presidio():
    """Presidio with the English spaCy model, its UK recognizers and one of our own for the
    employee number. Imported only here: Presidio is only in presidio.txt."""
    import presidio_analyzer.predefined_recognizers as recognizers
    from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    language = {"nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": "en_core_web_md"}]}
    nlp = NlpEngineProvider(nlp_configuration=language).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    for name in dir(recognizers):  # UkPostcodeRecognizer, UkNinoRecognizer, …
        if name.startswith("Uk") and name.endswith("Recognizer"):  # switched off by default
            analyzer.registry.add_recognizer(getattr(recognizers, name)())
    employee_number = Pattern(name="employee_number", regex=r"\b\d{6}\b", score=0.3)
    analyzer.registry.add_recognizer(PatternRecognizer(
        supported_entity="EMPLOYEE_NUMBER", supported_language="en",
        patterns=[employee_number], context=["employee", "emp", "staff"]))
    return analyzer


def method(name):
    """One function: text in, findings out."""
    if name == "rules":
        return by_rules
    if name == "presidio":
        analyzer = build_presidio()
        return lambda text: from_presidio(
            analyzer.analyze(text=text, language="en", score_threshold=THRESHOLD))
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                    api_key=os.environ.get("LLM_API_KEY", "local"))
    if name == "model":
        return lambda text: by_model(text, client)
    return lambda text: detect(text, client)  # both


def ms(seconds):
    value = seconds * 1000
    return f"{value:,.1f}" if value < 10 else f"{value:,.0f}"


def examples(title, pairs, width=86):
    line = title
    for wording, kind in pairs:
        part = f" “{wording}” ({kind}),"
        if len(line) + len(part) > width - 2:
            return line + " …"
        line += part
    return line.rstrip(",")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["rules", "model", "both", "presidio"])
    parser.add_argument("--data", type=Path, default=TEST_SET)
    args = parser.parse_args()
    rows = load(args.data)
    find = method(args.method)
    findings_per_question, times, failures = [], [], 0
    for row in rows:
        start = time.perf_counter()
        try:
            findings = find(row["question"])
        except ValueError:  # invalid answer from the model: nothing found
            findings, failures = [], failures + 1
        times.append(time.perf_counter() - start)
        findings_per_question.append(findings)
    result = evaluate(rows, findings_per_question)
    total = [sum(n[i] for n in result["per_kind"].values()) for i in (0, 1)]
    print(f"{args.data.name}: {len(rows)} questions, {total[1]} items, {args.method}")
    if total[1]:
        print(f"{'Kind':<16}found")
        for kind, (hits, count) in result["per_kind"].items():
            print(f"{kind:<16}{hits:>2} of {count}")
        print(f"{'together':<16}{total[0]:>2} of {total[1]}")
    print(f"False alarms: {len(result['false_alarms'])}   "
          f"over-masked: {round(100 * result['over_masked'])}%   "
          f"median: {ms(statistics.median(times))} ms per question"
          + (f"   failures: {failures}" if failures else ""))
    if result["missed"]:
        print(examples("missed:", result["missed"]))
    if result["false_alarms"]:
        print(examples("false alarms:", result["false_alarms"]))


if __name__ == "__main__":
    main()
