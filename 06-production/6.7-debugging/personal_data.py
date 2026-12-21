"""New in 6.6: find personal data in a question and mask it.

Two ways: rules (regular expressions) for fixed formats and a language model for names
and health. Both return findings: start, end and kind in the text.
"""
import json
import os
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ValidationError

KINDS = ("NAME", "EMAIL", "PHONE", "IBAN", "DATE_OF_BIRTH", "ADDRESS", "EMPLOYEE_NUMBER",
         "HEALTH")
MONTHS = ("January|February|March|April|May|June|July|August|September|October|November"
          "|December")
STREET = (r"(?:Street|St|Road|Rd|Avenue|Ave|Lane|Close|Way|Drive|Grove|Gardens|Place"
          r"|Crescent|Terrace|Square|Row|Walk|Mews|Hill)")
POSTCODE = r"[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}"

PATTERNS = {  # built on the development set, measured on the test set
    "EMAIL": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "PHONE": r"(?:\+44 ?|\b0)\d{2,4} ?\d{3,4} ?\d{3,4}\b",
    "IBAN": r"\bGB\d{2} ?[A-Z]{4}(?: ?\d{4}){3} ?\d{2}\b",
    "DATE_OF_BIRTH": rf"\b\d{{1,2}} (?:{MONTHS}) \d{{4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b",
    "EMPLOYEE_NUMBER": r"(?<=[Ee]mployee number )\d{6}\b",  # only after the keyword
    "ADDRESS": rf"\b\d+[A-Za-z]? (?:[A-Z][\w'-]* )+{STREET}\.?, [A-Z][\w'-]+"
               rf"(?: [A-Z][\w'-]+)* {POSTCODE}\b",
}

PROMPT = """Find all personal data in the text: details that relate to a specific
natural person. Kinds:
NAME: first name or surname of a person (also just one of the two).
EMAIL, PHONE, IBAN, ADDRESS (street, house number, postcode, town of a person).
DATE_OF_BIRTH: date of birth of a person.
EMPLOYEE_NUMBER: number of an employee.
HEALTH: illness, disability, pregnancy or treatment of a person.
Return every item word for word as it stands in the text, without changing anything.
Companies, places without a person and appointments are not personal data.
If there are none, return an empty list."""

UNCHECKED = "<NOT CHECKED>"
EDGE = " \t\n,.;:!?\"'“”‘’()"  # what the model sometimes returns around an item


@dataclass(frozen=True)
class Finding:
    """One place in the text: text[start:end] is an item of this kind."""
    start: int
    end: int
    kind: str


class Item(BaseModel):
    kind: Literal[KINDS]
    text: str


class Items(BaseModel):
    items: list[Item]


def iban_valid(iban):
    """Check digits of the IBAN: country code and check digits to the end, every character
    as a number (A = 10 … Z = 35), the whole number divided by 97 must leave 1."""
    chars = iban.replace(" ", "")
    chars = chars[4:] + chars[:4]
    return int("".join(str(int(c, 36)) for c in chars)) % 97 == 1


def by_rules(text):
    """All matches of all patterns; an IBAN only if its check digits are right."""
    findings = []
    for kind, pattern in PATTERNS.items():
        for match in re.finditer(pattern, text):
            if kind == "IBAN" and not iban_valid(match.group()):
                continue
            findings.append(Finding(match.start(), match.end(), kind))
    return sorted(findings, key=lambda f: (f.start, f.end))


def by_model(text, client):
    """The language model names items; the code looks for each in the text, like the
    evidence in 5.1, ignoring upper and lower case. If one is not in the text, we do not
    know where it is: then the question counts as not checked (ValueError)."""
    schema = {"name": "items", "schema": Items.model_json_schema()}
    content = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "system", "content": PROMPT},
                  {"role": "user", "content": text}],
        temperature=0,
        response_format={"type": "json_schema", "json_schema": schema},
        extra_body=json.loads(os.environ.get("LLM_EXTRA_BODY", "{}")),
    ).choices[0].message.content
    try:
        named = Items.model_validate_json(content).items
    except ValidationError as error:
        raise ValueError("Invalid answer from the detector") from error
    findings = []
    for item in named:
        words = item.text.strip(EDGE).split()
        if not words:
            continue
        pattern = r"\s+".join(re.escape(w) for w in words)  # any number of spaces
        matches = [Finding(m.start(), m.end(), item.kind)
                   for m in re.finditer(pattern, text, re.IGNORECASE)]  # every place
        if not matches:
            raise ValueError("An item from the detector is not in the text")
        findings += matches
    return findings


def detect(text, client):
    """Rules and model together: sorted, every finding once."""
    return sorted(set(by_rules(text)) | set(by_model(text, client)),
                  key=lambda f: (f.start, f.end, f.kind))


def mask(text, findings):
    """Replaces every finding with <KIND>. Overlapping findings become one range; it gets
    the kind of the longest finding in it."""
    ranges = []  # [start, end, longest finding]
    for f in sorted(findings, key=lambda f: (f.start, -f.end)):
        if ranges and f.start < ranges[-1][1]:
            current = ranges[-1]
            current[1] = max(current[1], f.end)
            if f.end - f.start > current[2].end - current[2].start:
                current[2] = f
        else:
            ranges.append([f.start, f.end, f])
    for start, end, longest in reversed(ranges):  # from the back, the places stay put
        text = text[:start] + f"<{longest.kind}>" + text[end:]
    return text


def items_from(text, findings):
    """What was found, as (kind, wording), each once."""
    return list(dict.fromkeys((f.kind, text[f.start:f.end]) for f in findings))


def find_again(text, items):
    """Finds known items in another text, ignoring upper and lower case. Of a name also
    every part as a whole word, for example "Ms Kowalski", also with a possessive 's."""
    findings = []
    for kind, wording in items:
        if not wording.strip():
            continue  # an empty pattern would match every place
        patterns = [re.escape(wording)]
        if kind == "NAME":
            patterns += [rf"(?<!\w){re.escape(part)}(?:['’]s)?(?!\w)"
                         for part in wording.split() if len(part) >= 3]
        for p in patterns:
            findings += [Finding(m.start(), m.end(), kind)
                         for m in re.finditer(p, text, re.IGNORECASE)]
    return findings


def mask_all(value, items):
    """Masks every text in lists and dictionaries, however deeply they are nested."""
    if isinstance(value, str):
        return mask(value, find_again(value, items))
    if isinstance(value, list):
        return [mask_all(v, items) for v in value]
    if isinstance(value, dict):
        return {k: mask_all(v, items) for k, v in value.items()}
    return value


def unchecked(value, replace=False):
    """Without a check, nothing of question, answer and evidence stays in plain text: every
    text below them is replaced, however deep it is."""
    if isinstance(value, str):
        return UNCHECKED if replace else value
    if isinstance(value, list):
        return [unchecked(v, replace) for v in value]
    if isinstance(value, dict):
        return {k: unchecked(v, replace or k in ("question", "answer", "evidence"))
                for k, v in value.items()}
    return value
